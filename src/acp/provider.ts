import {
  calculateCost,
  createAssistantMessageEventStream,
  type Api,
  type AssistantMessage,
  type AssistantMessageEventStream,
  type Context,
  type Message,
  type Model,
  type TextContent,
  type ThinkingContent,
  type Tool,
  type ToolCall,
  type ToolResultMessage,
} from "@earendil-works/pi-ai";
import * as piAi from "@earendil-works/pi-ai";
import {
  runWithDiagnostics,
  setLastEndpoint,
  setLastError,
  setLastLatencyMs,
  setLastResolvedRuntimeModel,
  setLastStatus,
} from "../diagnostics/diagnostics.js";
import { StopReason } from "../types/enums.js";
import type { AntigravityStreamOptions } from "../types/types.js";
import { redactSecrets } from "../utils/security.js";
import { cleanText } from "../utils/text.js";
import { antigravityEnv, isRecord, sanitizeText } from "../utils/util.js";
import {
  filterPiToolsForAcpBridge,
  type IncomingPiToolCall,
  type McpToolCallResult,
} from "./mcp-bridge.js";
import type { AcpPromptBlock, AcpPromptUsage, AcpSessionUpdate } from "./protocol.js";
import {
  isInternalPiMcpToolCall,
  type AcpSessionManager,
  type ActiveAcpTurnController,
  type ActiveAcpTurnSink,
} from "./session.js";

const MAX_HANDOFF_CHARS = 48_000;
const MAX_HANDOFF_MSG_CHARS = 24_000;
const TOOL_BATCH_COALESCE_MS = 35;
const DEFAULT_ACP_IDLE_TIMEOUT_MS = 300_000;
const MIN_ACP_IDLE_TIMEOUT_MS = 10;

function getAcpIdleTimeoutMs(): number {
  const raw = antigravityEnv("ACP_IDLE_TIMEOUT_MS");
  if (raw === undefined || raw === "") return DEFAULT_ACP_IDLE_TIMEOUT_MS;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed) || parsed < 0) return DEFAULT_ACP_IDLE_TIMEOUT_MS;
  if (parsed === 0) return 0;
  return Math.max(MIN_ACP_IDLE_TIMEOUT_MS, Math.floor(parsed));
}

export function extractPiTools(context: Context): Tool[] {
  const getCurrentTools = (piAi as { getCurrentTools?: (messages: unknown) => Tool[] })
    .getCurrentTools;
  if (typeof getCurrentTools === "function") {
    try {
      const fromTranscript = getCurrentTools(context.messages);
      if (Array.isArray(fromTranscript) && fromTranscript.length > 0) {
        return fromTranscript;
      }
    } catch {
      // Fall back to context.tools
    }
  }
  return Array.isArray(context.tools) ? context.tools : [];
}

function firstMessageFingerprint(messages: readonly Message[]): string | undefined {
  const first = messages[0];
  if (!first) return undefined;
  const text = extractMessageText(first);
  return `${first.role}:${text.length}:${text.slice(0, 120)}:${text.slice(-120)}`;
}

function extractMessageText(message: Message): string {
  if (typeof message.content === "string") return message.content.trim();
  if (!Array.isArray(message.content)) return "";
  const parts: string[] = [];
  for (const block of message.content) {
    if (block.type === "text" && block.text) {
      parts.push(block.text);
    }
  }
  return parts.join("\n").trim();
}

function extractMessageImages(
  message: Message,
): Array<{ type: "image"; data: string; mimeType: string }> {
  if (!Array.isArray(message.content)) return [];
  return message.content.flatMap((item) =>
    item.type === "image" && item.data && item.mimeType
      ? [{ type: "image", data: item.data, mimeType: item.mimeType }]
      : [],
  );
}

function userMessageToPromptBlocks(message: Message): AcpPromptBlock[] {
  const blocks: AcpPromptBlock[] = [];
  if (typeof message.content === "string") {
    if (message.content.trim()) {
      blocks.push({ type: "text", text: sanitizeText(message.content) });
    }
    return blocks;
  }
  if (!Array.isArray(message.content)) return blocks;

  for (const item of message.content) {
    if (item.type === "text" && item.text) {
      blocks.push({ type: "text", text: sanitizeText(item.text) });
    } else if (item.type === "image") {
      if (item.data && item.mimeType) {
        blocks.push({ type: "image", data: item.data, mimeType: item.mimeType });
      }
    }
  }
  return blocks;
}

function piToolResultToMcpResult(msg: ToolResultMessage): McpToolCallResult {
  const content: McpToolCallResult["content"] = [];
  for (const item of msg.content ?? []) {
    if (item.type === "text") {
      content.push({ type: "text", text: sanitizeText(item.text) });
    } else if (item.type === "image" && item.data && item.mimeType) {
      content.push({ type: "image", data: item.data, mimeType: item.mimeType });
    }
  }
  if (content.length === 0) {
    content.push({ type: "text", text: msg.isError ? "Tool execution failed." : "(no output)" });
  }
  return { content, isError: msg.isError };
}

function collectTrailingTurnContinuation(messages: readonly Message[]): {
  toolResults: ToolResultMessage[];
  steeringMessages: Message[];
} {
  const steeringMessages: Message[] = [];
  const toolResults: ToolResultMessage[] = [];
  for (let i = messages.length - 1; i >= 0; i--) {
    const msg = messages[i];
    if (msg.role === "assistant") break;
    if (msg.role === "user") {
      steeringMessages.unshift(msg);
    } else if (msg.role === "toolResult") {
      toolResults.unshift(msg);
    }
    // Ignore `role === "system"` tool-state declarations inserted mid-turn by Pi.
  }
  return { toolResults, steeringMessages };
}

function formatHandoffEntry(msg: Message): string | undefined {
  const text = extractMessageText(msg);
  if (!text) return undefined;
  const snippet = cleanText(text, MAX_HANDOFF_MSG_CHARS);
  if (!snippet) return undefined;
  const roleLabel = msg.role === "user" ? "User" : "Assistant";
  return `[${roleLabel}]: ${snippet}`;
}

/**
 * Build a compact handoff preamble when a fresh ACP session inherits prior Pi
 * conversation turns (for example, after switching models mid-chat or branching).
 * Pins `prior[0]` first so an older compaction summary is preserved even when
 * recent messages exceed the total handoff budget.
 */
export function buildPriorContextHandoff(
  messages: readonly Message[],
  lastUserIndex: number,
): string | undefined {
  const prior = messages
    .slice(0, lastUserIndex)
    .filter((m) => m.role === "user" || m.role === "assistant");
  if (prior.length === 0) return undefined;

  const pinned = formatHandoffEntry(prior[0]);
  const tail: string[] = [];
  let budget = MAX_HANDOFF_CHARS;
  if (pinned) {
    budget -= pinned.length + 2;
  }

  for (let i = prior.length - 1; i >= 1; i--) {
    const entry = formatHandoffEntry(prior[i]);
    if (!entry) continue;
    if (entry.length + 2 > budget && (pinned !== undefined || tail.length > 0)) break;
    tail.unshift(entry);
    budget -= entry.length + 2;
  }

  const lines = pinned ? [pinned, ...tail] : tail;
  if (lines.length === 0) return undefined;
  return [
    "<pi_conversation_context>",
    "The following prior conversation turns occurred in Pi before this Antigravity ACP session started:",
    ...lines,
    "</pi_conversation_context>",
  ].join("\n\n");
}

function mapStopReason(stopReason: string | undefined): AssistantMessage["stopReason"] {
  switch (stopReason) {
    case "max_tokens":
      return StopReason.Length;
    case "cancelled":
      return "aborted";
    default:
      return StopReason.Stop;
  }
}

function applyAcpUsage(
  output: AssistantMessage,
  model: Model<Api>,
  usage: AcpPromptUsage | undefined,
  contextUsed?: number,
  modelRounds = 1,
): void {
  const used =
    typeof contextUsed === "number" && Number.isFinite(contextUsed) ? Math.round(contextUsed) : 0;
  const hasContextUsed = used > 0;
  if (!usage) {
    if (hasContextUsed) {
      output.usage = {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: used,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      };
    }
    return;
  }
  let input = usage.inputTokens ?? 0;
  let outputTokens = (usage.outputTokens ?? 0) + (usage.thoughtTokens ?? 0);
  let cacheRead = usage.cachedReadTokens ?? 0;
  let cacheWrite = usage.cachedWriteTokens ?? 0;
  const rawPrompt = input + cacheRead + cacheWrite;
  let totalTokens = usage.totalTokens ?? rawPrompt + outputTokens;

  // Price the raw cumulative per-turn bill first so billing totals stay accurate.
  const rawUsage = {
    input,
    output: outputTokens,
    cacheRead,
    cacheWrite,
    totalTokens,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  };
  calculateCost(model, rawUsage);

  // `agy acp` reports cumulative prompt, output, and thought token totals across
  // every internal round in one `session/prompt` turn, while Pi reads the final
  // message's usage (`totalTokens` and `input + cacheRead`) as live context fill.
  // Normalize whenever Pi saw multiple tool rounds OR whenever cumulative prompt
  // tokens exceed the live `usage_update.used` fill (e.g., when `agy` runs
  // built-in tools like `search_web` without yielding a Pi MCP tool round).
  const rounds = Math.max(1, modelRounds);
  const cumulativeExceedsContext = hasContextUsed && rawPrompt > used;
  if (rounds > 1 || cumulativeExceedsContext) {
    const effectiveRounds = cumulativeExceedsContext
      ? Math.max(rounds, Math.round(rawPrompt / used))
      : rounds;
    outputTokens = Math.round(outputTokens / effectiveRounds);
    if (hasContextUsed) {
      outputTokens = Math.min(outputTokens, Math.floor(used * 0.5));
      const targetPrompt = Math.max(0, used - outputTokens);
      if (rawPrompt > 0) {
        const scale = targetPrompt / rawPrompt;
        input = Math.round(input * scale);
        cacheRead = Math.round(cacheRead * scale);
        cacheWrite = Math.round(cacheWrite * scale);
        const drift = targetPrompt - (input + cacheRead + cacheWrite);
        if (drift !== 0) {
          if (cacheRead > 0 || cacheRead + drift >= 0) {
            cacheRead = Math.max(0, cacheRead + drift);
          } else {
            input = Math.max(0, input + drift);
          }
        }
      } else {
        cacheRead = targetPrompt;
      }
      totalTokens = used;
    } else if (rawPrompt > 0) {
      input = Math.round(input / effectiveRounds);
      cacheRead = Math.round(cacheRead / effectiveRounds);
      cacheWrite = Math.round(cacheWrite / effectiveRounds);
      totalTokens = input + outputTokens + cacheRead + cacheWrite;
    } else {
      totalTokens = outputTokens;
    }
  } else if (hasContextUsed) {
    // Report live context occupancy without rescaling the single-round component counts.
    totalTokens = used;
  }

  // Pi detects silent overflow from input + cacheRead, not totalTokens.
  const cw = model.contextWindow;
  if (hasContextUsed && rawPrompt > 0 && cw > 0 && used > cw) {
    const need = cw + 1 - (input + cacheRead);
    if (need > 0) {
      const fromWrite = Math.min(cacheWrite, need);
      cacheWrite -= fromWrite;
      outputTokens -= Math.min(outputTokens, need - fromWrite);
      if (cacheRead > 0 || input === 0) {
        cacheRead += need;
      } else {
        input += need;
      }
    }
    totalTokens = used;
  }

  output.usage = {
    input,
    output: outputTokens,
    cacheRead,
    cacheWrite,
    totalTokens,
    cost: rawUsage.cost,
  };
}

/**
 * Stream a turn through the official `agy acp` subprocess using Pi's
 * `AssistantMessageEventStream` interface, seamlessly bridging Pi tools over
 * the local loopback MCP server so Pi executes and renders tools natively.
 */
export function streamAntigravityAcp(
  model: Model<Api>,
  context: Context,
  options: AntigravityStreamOptions | undefined,
  manager: AcpSessionManager,
  extra?: {
    resumeSessionId?: string;
    resumeFirstMessageKey?: string;
    compactedSinceLastSession?: boolean;
    forceFreshSession?: boolean;
    cwd?: string;
  },
): AssistantMessageEventStream {
  const stream = createAssistantMessageEventStream();

  void runWithDiagnostics(async () => {
    const startedAt = Date.now();
    const output: AssistantMessage = {
      role: "assistant",
      content: [],
      api: model.api,
      provider: model.provider,
      model: model.id,
      usage: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      },
      stopReason: StopReason.Stop,
      timestamp: Date.now(),
    };

    let activeBlock:
      | { kind: "thinking"; index: number; block: ThinkingContent }
      | { kind: "text"; index: number; block: TextContent }
      | undefined;
    let streamFinished = false;

    const idleTimeoutMs = getAcpIdleTimeoutMs();
    let watchdogTarget: ActiveAcpTurnController | undefined;
    let watchdogTimer: ReturnType<typeof setTimeout> | undefined;

    const clearWatchdogTimer = () => {
      if (watchdogTimer) {
        clearTimeout(watchdogTimer);
        watchdogTimer = undefined;
      }
    };
    const pauseIdleWatchdog = () => {
      watchdogTarget = undefined;
      clearWatchdogTimer();
    };
    const scheduleIdleWatchdog = () => {
      clearWatchdogTimer();
      if (idleTimeoutMs <= 0 || streamFinished || !watchdogTarget) return;
      watchdogTimer = setTimeout(() => {
        watchdogTimer = undefined;
        if (streamFinished || !watchdogTarget) return;
        const target = watchdogTarget;
        watchdogTarget = undefined;
        const reason = `Antigravity ACP stalled: no activity for ${idleTimeoutMs}ms`;
        try {
          if (manager.getActiveTurn() === target) {
            manager.cancelActiveTurn(reason);
          } else {
            target.cancel(reason);
          }
        } catch {
          // The stream still fails below even if cancellation cleanup throws.
        }
        finishWithError(new Error(reason), false);
      }, idleTimeoutMs);
      watchdogTimer.unref?.();
    };
    const armIdleWatchdog = (controller: ActiveAcpTurnController) => {
      watchdogTarget = controller;
      scheduleIdleWatchdog();
    };
    const touchIdleWatchdog = () => {
      if (watchdogTarget) scheduleIdleWatchdog();
    };

    const closeActiveBlock = () => {
      if (!activeBlock) return;
      if (activeBlock.kind === "thinking") {
        stream.push({
          type: "thinking_end",
          contentIndex: activeBlock.index,
          content: activeBlock.block.thinking,
          partial: output,
        });
      } else {
        stream.push({
          type: "text_end",
          contentIndex: activeBlock.index,
          content: activeBlock.block.text,
          partial: output,
        });
      }
      activeBlock = undefined;
    };

    const appendThinking = (delta: string) => {
      if (!delta || streamFinished) return;
      if (activeBlock && activeBlock.kind !== "thinking") {
        closeActiveBlock();
      }
      if (!activeBlock) {
        const block: ThinkingContent = { type: "thinking", thinking: "" };
        output.content.push(block);
        activeBlock = { kind: "thinking", index: output.content.length - 1, block };
        stream.push({ type: "thinking_start", contentIndex: activeBlock.index, partial: output });
      }
      if (activeBlock.kind === "thinking") {
        activeBlock.block.thinking += delta;
        stream.push({
          type: "thinking_delta",
          contentIndex: activeBlock.index,
          delta,
          partial: output,
        });
      }
    };

    const appendText = (delta: string) => {
      if (!delta || streamFinished) return;
      if (activeBlock && activeBlock.kind !== "text") {
        closeActiveBlock();
      }
      if (!activeBlock) {
        const block: TextContent = { type: "text", text: "" };
        output.content.push(block);
        activeBlock = { kind: "text", index: output.content.length - 1, block };
        stream.push({ type: "text_start", contentIndex: activeBlock.index, partial: output });
      }
      if (activeBlock.kind === "text") {
        activeBlock.block.text += delta;
        stream.push({
          type: "text_delta",
          contentIndex: activeBlock.index,
          delta,
          partial: output,
        });
      }
    };

    let onAbort: (() => void) | undefined;
    let resolveTurnWait: (() => void) | undefined;

    const finishWithToolCalls = (turn: ActiveAcpTurnController, calls: IncomingPiToolCall[]) => {
      if (streamFinished) return;
      streamFinished = true;
      turn.toolRounds += 1;
      pauseIdleWatchdog();
      closeActiveBlock();
      turn.detachSink();

      for (const call of calls) {
        const block: ToolCall = {
          type: "toolCall",
          id: call.id,
          name: call.name,
          arguments: call.arguments,
        };
        output.content.push(block);
        const contentIndex = output.content.length - 1;
        stream.push({ type: "toolcall_start", contentIndex, partial: output });
        stream.push({
          type: "toolcall_delta",
          contentIndex,
          delta: JSON.stringify(call.arguments),
          partial: output,
        });
        stream.push({ type: "toolcall_end", contentIndex, toolCall: block, partial: output });
      }

      output.stopReason = StopReason.ToolUse;
      setLastStatus(200);
      setLastLatencyMs(Date.now() - startedAt);
      setLastError(undefined);
      manager.ui.clearTurn();
      stream.push({ type: "done", reason: "toolUse", message: output });
      stream.end();
      resolveTurnWait?.();
    };

    const finishWithDone = (
      result: { stopReason?: string; usage?: AcpPromptUsage },
      userTurnCount: number,
      turn?: ActiveAcpTurnController,
      firstMessageKey?: string,
    ) => {
      if (streamFinished) return;
      streamFinished = true;
      pauseIdleWatchdog();
      closeActiveBlock();
      applyAcpUsage(
        output,
        model,
        result.usage,
        turn?.lastContextUsed,
        (turn?.toolRounds ?? 0) + 1,
      );
      if (output.usage.totalTokens > 0) {
        manager.setLastContextUsed(output.usage.totalTokens);
      }
      output.stopReason = mapStopReason(result.stopReason);
      if (output.stopReason !== "aborted") {
        manager.markTurnSynced(userTurnCount, firstMessageKey);
      }
      setLastStatus(200);
      setLastLatencyMs(Date.now() - startedAt);
      setLastError(undefined);
      manager.ui.clearTurn();

      if (output.stopReason === "aborted") {
        stream.push({ type: "error", reason: "aborted", error: output });
      } else {
        stream.push({
          type: "done",
          reason: output.stopReason === StopReason.Length ? "length" : "stop",
          message: output,
        });
      }
      stream.end();
      resolveTurnWait?.();
    };

    const finishWithError = (error: Error, aborted: boolean) => {
      if (streamFinished) return;
      streamFinished = true;
      pauseIdleWatchdog();
      closeActiveBlock();
      const message = redactSecrets(error.message);
      output.stopReason = aborted ? "aborted" : StopReason.Error;
      output.errorMessage = message;
      setLastLatencyMs(Date.now() - startedAt);
      setLastError(message);
      manager.ui.clearTurn();
      stream.push({
        type: "error",
        reason: aborted ? "aborted" : "error",
        error: output,
      });
      stream.end();
      resolveTurnWait?.();
    };

    try {
      const messages = context.messages ?? [];
      const userTurnCount = messages.filter((m) => m.role === "user").length;
      const currentFirstMessageKey = firstMessageFingerprint(messages);
      const { toolResults: trailingToolResults, steeringMessages } =
        collectTrailingTurnContinuation(messages);
      const existingTurn = manager.getActiveTurn();

      // Case 1: Resuming an active ACP prompt turn after Pi natively executed tool call(s)
      // (including when the user or an extension queued steering message(s) after toolResult).
      if (existingTurn && trailingToolResults.length > 0) {
        const matched: Array<{ pending: IncomingPiToolCall; msg: ToolResultMessage }> = [];
        for (const msg of trailingToolResults) {
          const pending = existingTurn.suspendedCalls.get(msg.toolCallId);
          if (pending) {
            matched.push({ pending, msg });
          }
        }

        if (matched.length > 0) {
          const refreshedTools = filterPiToolsForAcpBridge(extractPiTools(context));
          if (refreshedTools.length > 0) {
            manager.mcpBridge.setTools(refreshedTools);
          }
          setLastEndpoint("acp://agy");
          manager.setActiveTurnSignal(options?.signal);
          manager.ui.beginTurn();
          stream.push({ type: "start", partial: output });

          const waitPromise = new Promise<void>((resolve) => {
            resolveTurnWait = resolve;
          });

          const sink: ActiveAcpTurnSink = {
            onActivity: touchIdleWatchdog,
            onThinking: appendThinking,
            onText: appendText,
            onToolBatch: (calls) => finishWithToolCalls(existingTurn, calls),
            onPromptDone: (result) => finishWithDone(result, userTurnCount, existingTurn, currentFirstMessageKey),
            onPromptError: (err, aborted) => finishWithError(err, aborted),
          };

          if (options?.signal) {
            onAbort = () => {
              manager.cancelActiveTurn("Antigravity ACP request aborted");
              finishWithError(new Error("Antigravity ACP request aborted"), true);
            };
            if (options.signal.aborted) {
              onAbort();
              return;
            }
            options.signal.addEventListener("abort", onAbort, { once: true });
          }

          // Attach sink BEFORE resolving suspended MCP calls so no output chunks are missed.
          existingTurn.attachSink(sink);

          const steeringText = steeringMessages
            .map((m) => extractMessageText(m))
            .filter(Boolean)
            .join("\n\n");
          const steeringImages = steeringMessages.flatMap((m) => extractMessageImages(m));

          for (let idx = 0; idx < matched.length; idx++) {
            const { pending, msg } = matched[idx];
            existingTurn.suspendedCalls.delete(msg.toolCallId);
            const mcpRes = piToolResultToMcpResult(msg);
            if (idx === matched.length - 1) {
              if (steeringText) {
                mcpRes.content.push({
                  type: "text",
                  text: `\n\n<user_steering_message>\nThe user queued a follow-up message while tools were running:\n${sanitizeText(steeringText)}\n</user_steering_message>`,
                });
              } else if (steeringImages.length > 0) {
                mcpRes.content.push({
                  type: "text",
                  text: "\n\n<user_steering_message>\nThe user queued a follow-up image while tools were running.\n</user_steering_message>",
                });
              }
              mcpRes.content.push(...steeringImages);
            }
            pending.resolve(mcpRes);
          }

          armIdleWatchdog(existingTurn);
          await waitPromise;
          return;
        }
      }

      // Case 2: Fresh user turn (cancel any stale suspended turn and await settlement).
      if (existingTurn) {
        manager.cancelActiveTurn("Superseded by new user turn");
      }
      await manager.waitForCancellation();

      let lastUserIndex = -1;
      for (let i = messages.length - 1; i >= 0; i--) {
        if (messages[i].role === "user") {
          lastUserIndex = i;
          break;
        }
      }
      if (lastUserIndex < 0) {
        throw new Error("Antigravity ACP requires a user message to send.");
      }

      let firstTrailingUserIndex = lastUserIndex;
      while (firstTrailingUserIndex > 0) {
        const prev = messages[firstTrailingUserIndex - 1];
        if (prev.role === "user" || prev.role === "system") {
          firstTrailingUserIndex--;
          continue;
        }
        break;
      }
      while (
        firstTrailingUserIndex < lastUserIndex &&
        messages[firstTrailingUserIndex].role !== "user"
      ) {
        firstTrailingUserIndex++;
      }

      const resumeMismatch = Boolean(
        extra?.resumeSessionId &&
        extra.resumeFirstMessageKey &&
        currentFirstMessageKey &&
        extra.resumeFirstMessageKey !== currentFirstMessageKey,
      );

      // If history shrank, branched, or was rewritten by compaction, reset the ACP session.
      const historyRewritten =
        Boolean(extra?.forceFreshSession) ||
        Boolean(extra?.compactedSinceLastSession) ||
        resumeMismatch ||
        (manager.syncedTurnCount > 0 && userTurnCount <= manager.syncedTurnCount) ||
        Boolean(
          manager.syncedFirstMessage &&
          currentFirstMessageKey &&
          currentFirstMessageKey !== manager.syncedFirstMessage,
        );

      setLastEndpoint("acp://agy");
      manager.setActiveTurnSignal(options?.signal);
      manager.ui.beginTurn();

      const piTools = extractPiTools(context);
      const ensured = await manager.ensureSession({
        cwd: extra?.cwd,
        resumeSessionId: (historyRewritten || extra?.forceFreshSession) ? undefined : extra?.resumeSessionId,
        firstMessageKey: currentFirstMessageKey,
        reset: historyRewritten,
        piTools,
        signal: options?.signal,
      });
      const sessionId = ensured.sessionId;
      const client = ensured.client;

      const resolvedModel = await manager.syncModelAndThinking({
        modelId: model.id,
        thinkingLevel: options?.reasoning ?? manager.ui.context?.thinkingLevel,
        signal: options?.signal,
      });
      setLastResolvedRuntimeModel(resolvedModel);

      const promptBlocks: AcpPromptBlock[] = [];
      for (let i = firstTrailingUserIndex; i <= lastUserIndex; i++) {
        if (messages[i].role === "user") {
          promptBlocks.push(...userMessageToPromptBlocks(messages[i]));
        }
      }
      if (promptBlocks.length === 0) {
        promptBlocks.push({ type: "text", text: "" });
      }
      if (ensured.isFresh && firstTrailingUserIndex > 0) {
        const handoff = buildPriorContextHandoff(messages, firstTrailingUserIndex);
        if (handoff) {
          promptBlocks.unshift({ type: "text", text: handoff });
        }
      }

      stream.push({ type: "start", partial: output });

      // Build the multi-turn ACP controller that bridges Pi MCP tool calls cleanly.
      const suspendedCalls = new Map<string, IncomingPiToolCall>();
      let currentSink: ActiveAcpTurnSink | undefined;
      let queuedCalls: IncomingPiToolCall[] = [];
      let batchTimer: ReturnType<typeof setTimeout> | undefined;
      let completedResult: { stopReason?: string; usage?: AcpPromptUsage } | undefined;
      let completedError: { error: Error; aborted: boolean } | undefined;
      let cancelled = false;
      let promptInFlight = false;
      let wakeCancelDelay: (() => void) | undefined;
      let cleanedUp = false;

      const flushToolBatch = () => {
        if (batchTimer) {
          clearTimeout(batchTimer);
          batchTimer = undefined;
        }
        if (queuedCalls.length === 0 || !currentSink) return;
        const batch = queuedCalls;
        queuedCalls = [];
        currentSink.onToolBatch(batch);
      };

      const cleanupTurn = () => {
        if (cleanedUp) return;
        cleanedUp = true;
        if (batchTimer) {
          clearTimeout(batchTimer);
          batchTimer = undefined;
        }
        unsubUpdates();
        if (manager.getActiveTurn() === controller) {
          manager.mcpBridge.setToolCallHandler(undefined);
          manager.setActiveTurn(undefined);
        }
      };

      const controller: ActiveAcpTurnController = {
        sessionId,
        suspendedCalls,
        toolRounds: 0,
        lastContextUsed: undefined,
        cancel: (reason?: string) => {
          cancelled = true;
          wakeCancelDelay?.();
          pauseIdleWatchdog();
          const err = new Error(reason || "Antigravity ACP request aborted");
          for (const [id, pending] of suspendedCalls) {
            suspendedCalls.delete(id);
            pending.reject(err);
          }
          for (const pending of queuedCalls) {
            pending.reject(err);
          }
          queuedCalls = [];
          if (promptInFlight) {
            client.cancel(sessionId);
          }
          cleanupTurn();
        },
        attachSink: (sink: ActiveAcpTurnSink) => {
          currentSink = sink;
          if (queuedCalls.length > 0) {
            flushToolBatch();
          } else if (completedResult) {
            const res = completedResult;
            completedResult = undefined;
            sink.onPromptDone(res);
          } else if (completedError) {
            const err = completedError;
            completedError = undefined;
            sink.onPromptError(err.error, err.aborted);
          }
        },
        detachSink: () => {
          currentSink = undefined;
        },
      };

      const unsubUpdates = manager.onSessionUpdate((notification) => {
        if (notification.sessionId !== sessionId) return;
        touchIdleWatchdog();
        currentSink?.onActivity?.();
        const update: AcpSessionUpdate = notification.update;
        switch (update.sessionUpdate) {
          case "agent_thought_chunk": {
            const text =
              isRecord(update.content) && typeof update.content.text === "string"
                ? sanitizeText(update.content.text)
                : "";
            currentSink?.onThinking(text);
            break;
          }
          case "agent_message_chunk": {
            const text =
              isRecord(update.content) && typeof update.content.text === "string"
                ? sanitizeText(update.content.text)
                : "";
            currentSink?.onText(text);
            break;
          }
          case "tool_call":
          case "tool_call_update": {
            const toolObj = update as {
              toolCallId?: string;
              name?: string;
              title?: string;
              kind?: string;
              status?: string;
              args?: unknown;
              rawInput?: unknown;
              locations?: Array<{ path?: string; line?: number }>;
            };
            // Hide internal Pi MCP schema reads & bridge calls so Pi's native tool UI is the single source of truth.
            if (isInternalPiMcpToolCall(toolObj, manager.mcpBridge.name)) {
              break;
            }
            if (typeof toolObj.toolCallId === "string") {
              manager.ui.onToolCall({
                toolCallId: toolObj.toolCallId,
                title: toolObj.title || toolObj.name,
                kind: toolObj.kind,
                status: toolObj.status,
                locations: Array.isArray(toolObj.locations) ? toolObj.locations : undefined,
              });
            }
            break;
          }
          case "plan": {
            if (Array.isArray(update.entries)) {
              manager.ui.onPlan(update.entries);
            }
            break;
          }
          case "usage_update": {
            const used = (update as { used?: unknown }).used;
            if (typeof used === "number" && Number.isFinite(used) && used >= 0) {
              controller.lastContextUsed = used;
              manager.setLastContextUsed(used);
            }
            break;
          }
          default:
            break;
        }
      });

      manager.mcpBridge.setToolCallHandler((call) => {
        if (cancelled) {
          call.reject(new Error("Antigravity ACP turn cancelled"));
          return;
        }
        suspendedCalls.set(call.id, call);
        queuedCalls.push(call);
        if (!batchTimer && currentSink) {
          batchTimer = setTimeout(flushToolBatch, TOOL_BATCH_COALESCE_MS);
        }
      });

      manager.setActiveTurn(controller);

      const waitPromise = new Promise<void>((resolve) => {
        resolveTurnWait = resolve;
      });

      controller.attachSink({
        onThinking: appendThinking,
        onText: appendText,
        onToolBatch: (calls) => finishWithToolCalls(controller, calls),
        onPromptDone: (result) => finishWithDone(result, userTurnCount, controller, currentFirstMessageKey),
        onPromptError: (err, aborted) => finishWithError(err, aborted),
      });
      armIdleWatchdog(controller);

      // Record the first-message fingerprint on dispatch so an aborted first turn
      // still detects an in-place compaction rewrite without inflating syncedTurnCount.
      manager.markFirstMessageSent(currentFirstMessageKey);

      if (options?.signal) {
        onAbort = () => {
          if (manager.getActiveTurn() === controller) {
            manager.cancelActiveTurn("Antigravity ACP request aborted");
          } else {
            controller.cancel("Antigravity ACP request aborted");
          }
          finishWithError(new Error("Antigravity ACP request aborted"), true);
        };
        if (options.signal.aborted) {
          onAbort();
          return;
        }
        options.signal.addEventListener("abort", onAbort, { once: true });
      }

      // Launch the ACP prompt in the background; it stays alive across Pi tool turns.
      // Retry briefly if `agy acp` is still draining a prior cancellation.
      const runPromptWithCancelRetry = async () => {
        for (let attempt = 0; ; attempt++) {
          if (cancelled || options?.signal?.aborted) {
            throw new Error("Antigravity ACP request aborted");
          }
          try {
            promptInFlight = true;
            try {
              return await client.prompt({ sessionId, prompt: promptBlocks });
            } finally {
              promptInFlight = false;
            }
          } catch (err) {
            const msg = err instanceof Error ? err.message : String(err);
            if (
              !cancelled &&
              !options?.signal?.aborted &&
              attempt < 6 &&
              /running prompt is being cancelled/i.test(msg)
            ) {
              await new Promise<void>((resolve) => {
                const finishDelay = () => {
                  clearTimeout(timer);
                  wakeCancelDelay = undefined;
                  resolve();
                };
                const timer = setTimeout(finishDelay, 350);
                wakeCancelDelay = finishDelay;
              });
              continue;
            }
            throw err;
          }
        }
      };

      const promptPromise = runPromptWithCancelRetry()
        .then((result) => {
          cleanupTurn();
          if (currentSink) {
            currentSink.onPromptDone(result);
          } else {
            completedResult = result;
          }
        })
        .catch((err: unknown) => {
          cleanupTurn();
          const error = err instanceof Error ? err : new Error(String(err));
          const aborted = cancelled || /\baborted\b/i.test(error.message);
          if (currentSink) {
            currentSink.onPromptError(error, aborted);
          } else {
            completedError = { error, aborted };
          }
        });
      controller.settledPromise = promptPromise;

      await waitPromise;
    } catch (error) {
      const err = error instanceof Error ? error : new Error(String(error));
      const aborted = Boolean(options?.signal?.aborted) || /\baborted\b/i.test(err.message);
      finishWithError(err, aborted);
    } finally {
      if (options?.signal && onAbort) {
        options.signal.removeEventListener("abort", onAbort);
      }
      manager.setActiveTurnSignal(undefined);
    }
  });

  return stream;
}
