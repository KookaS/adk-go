// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Package compaction summarizes older session events so an agent's prompt stays
// small as its conversation grows.
//
// A compaction never modifies or deletes history. Summarizing a range of events
// appends one new [session.Event] carrying a [session.EventCompaction] that
// records the covered timestamp range and the summary content. When the next
// prompt is built, the raw events inside that range are dropped and the summary
// is materialized in their place.
//
// # What each strategy achieves
//
// Sliding window replaces each group of invocations with one summary. By
// default each window also rolls up the summaries before it in the same branch
// and isolation scope, at no extra summarizer call, so each scope keeps a
// single rolling summary, except while the summarizer refuses the roll-up as
// too large (see Config.MaxSummaryTokens), and pays the recall cost described
// below on every window. Setting MaxSummaryTokens lets a scope's summaries
// accumulate up to that many tokens before they are rolled up, which keeps
// their detail longer. This is a bound per scope rather than a ceiling on the
// prompt: a prompt that sees several scopes, such as a root agent's, carries
// each scope's summaries, and raw events left between summaries are not
// counted.
//
// A negative MaxSummaryTokens turns rolling up off: summaries are never
// re-summarized, and prompt size grows with conversation length at a reduced
// constant factor. A long enough session then stops fitting the model's
// context window, and from then on every turn fails. A failed turn does not
// compact, so the session does not recover by itself.
//
// Tail retention bounds the prompt too: each new summary is seeded with the
// previous ones, so history stays as a single rolling summary plus a raw tail.
// It runs inside a turn, so it is also the strategy that catches a single long
// turn.
//
// # What bounding costs
//
// Bounding the prompt and remembering everything are not both available, and
// the difference between rolling summaries up and leaving an unrolled chain is
// exactly that trade. Tail retention recompresses its own summary on every
// pass, so a value stated early has to survive all of them. So does the sliding
// window's rolling summary. With a negative MaxSummaryTokens the sliding window
// never re-summarizes, so its summaries do not decay -- and that is the same
// property that keeps it from bounding.
//
// The loss, when it happens, is not gradual. Each pass either copies a value
// forward or generalizes it to its label -- "the deployment region" in place of
// "europe-west4" -- and a value replaced by its label cannot come back, because
// the next pass sees only the previous summary and the retained tail. So recall
// tends to be all or nothing rather than fading.
//
// The default summarizer prompt therefore requires concrete values to be
// carried forward verbatim. Measured with eight arbitrary facts stated early
// and probed after the events holding them had been summarized away, a prompt
// without that instruction lost every one of them in five conversations out of
// ten; the default lost none in nine. A custom PromptTemplate that drops the
// instruction reintroduces the loss, and asking only for a "concise" summary is
// enough to do it.
//
// Carrying values forward costs summarizer calls, because larger summaries
// cross TokenThreshold sooner: about twice as many in the same measurement.
// Where that matters, or where the detail absolutely cannot be lost, keep it
// out of the summary altogether. Compaction does not touch session state, and
// an Instruction referencing state with a {key} placeholder is re-templated on
// every request, so a value held there reaches the model however many passes
// have run.
//
// # Enabling both together
//
// Both strategies can be enabled at once, and they compose, but only when the
// sliding window leaves tail retention something to do.
//
// They share a candidate rule: tail retention summarizes the events no
// compaction already covers, and the sliding window covers everything it
// reaches, every CompactionInterval invocations. So tail retention fires only
// when more events have accumulated since the last sliding-window compaction
// than EventRetentionSize holds back. A short interval keeps that number small,
// and with a large retention size it never reaches it: tail retention never
// runs. By default the sliding window's own roll-up still bounds each branch
// and isolation scope's summaries; with a negative MaxSummaryTokens the prompt
// grows with the conversation as though tail retention were not configured at
// all.
//
// Measured end to end over 60 turns with a negative MaxSummaryTokens, so that
// only tail retention bounds the prompt, with a summary of about 500
// characters:
//
//	CompactionInterval   EventRetentionSize   final prompt
//	2                    10                   13,935 characters, growing
//	3                    10                    9,147 characters, growing
//	10                   10                       543 characters, bounded
//	20                    2                       495 characters, bounded
//	off                  10                       543 characters, bounded
//
// The rule of thumb is that EventRetentionSize has to be smaller than the
// events one compaction interval produces. Tail retention alone is the
// configuration that needs no arithmetic, and it is what an agent that wants a
// ceiling should reach for first -- bearing in mind what that ceiling costs in
// recall.
//
// Compaction is enabled per runner, through the Compaction field on
// runner.Config:
//
//	r, err := runner.New(runner.Config{
//		AppName:        "my-app",
//		Agent:          rootAgent,
//		SessionService: session.InMemoryService(),
//		Compaction: &compaction.Config{
//			CompactionInterval: 3,
//		},
//	})
package compaction

import (
	"context"
	"errors"
	"fmt"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/session"
)

// ErrCompaction marks an error as a compaction failure rather than a failure of
// the turn itself.
//
// Compaction is bookkeeping: the events of the turn are already persisted
// before it runs, so a failure costs a smaller prompt later, not the user's
// answer. It still surfaces, because a summarizer that never succeeds is worth
// knowing about, but a caller that would rather log it than fail the turn can
// tell the two apart:
//
//	for event, err := range r.Run(...) {
//		if errors.Is(err, compaction.ErrCompaction) {
//			log.Printf("compaction failed: %v", err)
//			continue
//		}
//		...
//	}
var ErrCompaction = errors.New("context compaction failed")

// Config configures context compaction for an application.
//
// Two strategies are available, and at least one must be enabled. A Config that
// enables neither is rejected by [Config.Validate], because it would cost a
// configuration step and do nothing; leave the whole Config nil to disable
// compaction:
//
//   - Sliding window (CompactionInterval, OverlapSize, MaxSummaryTokens) runs
//     after an invocation completes and summarizes whole invocations at a
//     time.
//   - Tail retention (TokenThreshold, EventRetentionSize) runs inside an
//     invocation before a model call and summarizes everything but the most
//     recent events once the prompt grows past a token budget.
//
// Both can be enabled at once and they compose, but not at every setting: the
// sliding window consumes the events tail retention would otherwise summarize,
// so tail retention only fires when more events accumulate between windows than
// EventRetentionSize holds back. A short interval with a large retention size
// leaves it permanently idle, and the prompt unbounded if MaxSummaryTokens is
// negative. See the package
// documentation for the measurements. Tail retention alone needs no such
// arithmetic.
type Config struct {
	// CompactionInterval is the number of new user-initiated invocations that,
	// once fully represented in the session's events, triggers a sliding-window
	// compaction. Zero, the default, disables sliding-window compaction.
	//
	// It also bounds the window: one compaction covers at most this many new
	// invocations, so enabling compaction on a session that already has a long
	// history drains the backlog a window at a time rather than summarizing all
	// of it in one call.
	CompactionInterval int

	// OverlapSize is how many already-compacted invocations to pull back into
	// the next sliding window, creating an overlap between consecutive
	// summaries for continuity. Only meaningful alongside CompactionInterval.
	//
	// At the default MaxSummaryTokens of zero it usually has no effect,
	// because a window then rolls up the summaries before it: the summary that
	// covers the overlapped invocations is rolled in instead of them, so they
	// reach the summarizer once, as that summary. The same holds whenever a
	// window rolls up. When a window rolls up one summary and another cannot
	// be rolled up (see MaxSummaryTokens), that one stays in the prompt and the
	// overlapped invocations it covers are not summarized again.
	//
	// It re-reads earlier invocations in a window that rolls up nothing, for
	// example: with a negative MaxSummaryTokens, with a positive one the
	// summaries are still under, when no summary in scope can be rolled up,
	// when the Summarizer refuses the roll-up (see MaxSummaryTokens), and when
	// the window holds nothing but overlap. The overlap is then repeated, not
	// shared: an invocation pulled back in is usually described by both
	// summaries (a new summary that re-reads an earlier one's whole range
	// replaces it instead), so the model sees it twice and the prompt
	// carries roughly OverlapSize invocations of extra text per summary.
	// That cannot be trimmed away afterwards, because by then the repetition
	// lives inside summary prose rather than in the ranges. Leave it at zero
	// unless summaries are visibly losing the thread between windows.
	//
	// With OverlapSize above zero, at any MaxSummaryTokens, selection can
	// return a window holding only turns that are already summarized, for
	// instance after a branch or isolation-scope change inside or right after
	// the overlap, or behind an unanswered call. Each compaction then
	// summarizes those turns again, can leave a second summary of them in the
	// prompt, and may stop advancing for the rest of the session.
	OverlapSize int

	// MaxSummaryTokens bounds the summaries a sliding window leaves in the
	// prompt. Only meaningful alongside CompactionInterval.
	//
	// When positive, a sliding-window compaction first adds up the summaries
	// already standing in for the branch and isolation scope it is about to
	// summarize, and if they hold more than this many tokens it hands them to
	// the Summarizer together with the new turns. The one summary that comes
	// back replaces the ones it rolled up. Summaries left by tail retention in
	// the same scope count and are rolled up too.
	//
	// A summary is not rolled up when doing so could drop an event from the
	// prompt: when an event stored after it but timestamped inside its range
	// is not in the window being summarized, or when its corrections disagree
	// about which events it leaves out. Such a summary stays in the prompt
	// beside the new one and is not counted against the budget.
	//
	// Zero, the default, rolls them up on every sliding-window compaction, so
	// each branch and isolation scope keeps a single rolling summary, the way
	// tail retention does. A negative value sets no bound: summaries are never
	// re-summarized, so each window adds one and the prompt grows with the
	// length of the conversation until it no longer fits the model's context
	// window. That was the only behavior before this field existed, and it is
	// what adk-python's sliding window does.
	//
	// A session built while summaries accumulated, before upgrading to a
	// version with this default or with a positive budget it has outgrown,
	// rolls up its whole chain in the next sliding-window compaction: one
	// Summarizer call receives every summary standing in the scope along with
	// the new invocations. With a long chain that transcript can be large; see
	// below for what the default LLMSummarizer does with one over its limit.
	//
	// Tokens are estimated from the summaries' text at four characters per
	// token, the same approximation tail retention uses before a model has
	// reported a count, not measured by a model. The bound applies to each
	// branch and isolation scope separately, and the summaries of one scope can
	// reach about this budget plus one summary before they are rolled up. A
	// prompt that sees several scopes, such as a root agent's, carries one such
	// set of summaries per scope, and the raw events between summaries are not
	// counted.
	//
	// Rolling up costs no extra Summarizer call, since it rides on a window that
	// is being summarized anyway, but that call's transcript grows by the
	// summaries it rolls up. It also costs recall the way tail retention does:
	// a rolled-up summary is recompressed, so a detail survives only if each
	// pass carries it forward, and the start of the prompt changes on every
	// roll-up, which invalidates a cached prompt prefix. A larger budget rolls
	// up less often and keeps more of each summary's detail for longer. The
	// budget must comfortably exceed the size of one summary: once a single
	// rolled-up summary holds more than the budget, every later window rolls
	// it up again and it is recompressed on every compaction.
	//
	// [LLMSummarizer], which the runner supplies when Summarizer is nil,
	// renders a rolled-up summary whole: MaxToolContentChars does not cut it,
	// and a transcript over MaxTranscriptChars is shrunk by cutting the other
	// parts, never the summary. A roll-up's transcript therefore carries every
	// summary it rolls up in full, roughly 4×MaxSummaryTokens characters (one
	// summary at the default of zero), plus one window's new turns, and
	// LLMSummarizerConfig.MaxTranscriptChars (200,000 characters by default)
	// must comfortably exceed that. When the summaries leave the new turns no
	// room under it, LLMSummarizer refuses the roll-up before calling its
	// model, and the sliding window summarizes the window again, once, without
	// rolling the summaries up. They stay in the prompt: the new summary
	// replaces one only when the window re-reads that summary's whole range,
	// which takes an OverlapSize of at least the invocations it covers, and one
	// the window re-reads only in part stays beside it. The next window adds
	// one more summary, so the bound is not kept until MaxTranscriptChars is
	// raised, and the compact_events span records each skipped roll-up. The
	// fallback applies to that refusal only, reaching the sliding window from
	// an LLMSummarizer, from a type that embeds one, or from a Summarizer that
	// returns it as is or wrapped with %w. Any other failure fails the
	// compaction. A Summarizer that refuses large transcripts by its own rule,
	// or that replaces LLMSummarizer's refusal with an error not wrapping it,
	// is refused again on the next window, which is seeded with the same
	// summaries, so the sliding window stops compacting until the limit is
	// raised.
	MaxSummaryTokens int

	// TokenThreshold is the prompt token count at which intra-invocation
	// tail-retention compaction fires before a model call. Zero, the default,
	// disables tail-retention compaction.
	//
	// Summaries produced by this strategy do not pass through the plugin
	// pipeline. The sliding window runs after an invocation and its summary
	// takes the runner's normal append path, where a plugin sees it like any
	// other event. Tail retention runs inside an invocation and appends
	// directly, so a plugin does not see it. An application relying on a plugin
	// to redact content before it is stored should know these events bypass it,
	// because nothing reports that they did.
	//
	// Neither ADK Kotlin nor adk-python runs a plugin hook on either compaction
	// path: SlidingWindowEventCompactor, TokenThresholdEventCompactor and
	// CompactionRequestProcessor all append straight through the session
	// service. Kotlin is the closer reference here, because this stack's design
	// was adapted from its compaction document.
	//
	// Parity is why it is written down, not why it is right. adk-python's
	// compaction has no exclusions, no positional guard and no race check, so
	// "the reference does this" is evidence about consistency and not about
	// safety. The reason to leave it is that running plugins inside an
	// invocation is a behavior change, and the reason to document it is that a
	// silent gap in a redaction path is worse than a stated one.
	TokenThreshold int

	// EventRetentionSize is how many of the most recent events are kept raw
	// when tail-retention compaction fires. Everything older is summarized.
	// Only meaningful alongside TokenThreshold, and required with it: at zero
	// the window would extend to the newest event, which includes the question
	// the model is about to answer, so the turn in progress would be summarized
	// out of its own prompt.
	EventRetentionSize int

	// Summarizer produces the summary content. When nil, the runner supplies an
	// [LLMSummarizer] backed by the root agent's model, which therefore has to
	// be an LLM agent.
	Summarizer Summarizer
}

// hasSlidingWindow reports whether sliding-window compaction is enabled.
func (c *Config) hasSlidingWindow() bool {
	return c != nil && c.CompactionInterval > 0
}

// hasTailRetention reports whether tail-retention compaction is enabled.
func (c *Config) hasTailRetention() bool {
	return c != nil && c.TokenThreshold > 0
}

// Validate reports whether the configuration is usable.
//
// A nil Config is valid and means compaction is disabled. A non-nil Config with
// no strategy enabled is not: allocating one and setting nothing is a mistake
// worth reporting rather than silently doing nothing, and nil already expresses
// "disabled".
func (c *Config) Validate() error {
	if c == nil {
		return nil
	}
	if c.CompactionInterval < 0 {
		return fmt.Errorf("CompactionInterval must not be negative, got %d", c.CompactionInterval)
	}
	if c.OverlapSize < 0 {
		return fmt.Errorf("OverlapSize must not be negative, got %d", c.OverlapSize)
	}
	if c.TokenThreshold < 0 {
		return fmt.Errorf("TokenThreshold must not be negative, got %d", c.TokenThreshold)
	}
	if c.EventRetentionSize < 0 {
		return fmt.Errorf("EventRetentionSize must not be negative, got %d", c.EventRetentionSize)
	}
	if c.OverlapSize > 0 && c.CompactionInterval == 0 {
		return fmt.Errorf("OverlapSize is set to %d but CompactionInterval is 0, so sliding-window compaction never runs", c.OverlapSize)
	}
	if c.MaxSummaryTokens != 0 && c.CompactionInterval == 0 {
		return fmt.Errorf("MaxSummaryTokens is set to %d but CompactionInterval is 0, so sliding-window compaction never runs", c.MaxSummaryTokens)
	}
	if c.TokenThreshold > 0 && c.EventRetentionSize == 0 {
		return fmt.Errorf("TokenThreshold is set to %d but EventRetentionSize is 0, so a compaction would summarize the whole conversation including the turn being answered", c.TokenThreshold)
	}
	if c.EventRetentionSize > 0 && c.TokenThreshold == 0 {
		return fmt.Errorf("EventRetentionSize is set to %d but TokenThreshold is 0, so tail-retention compaction never runs", c.EventRetentionSize)
	}
	if !c.hasSlidingWindow() && !c.hasTailRetention() {
		return fmt.Errorf("no compaction strategy is enabled, set CompactionInterval or TokenThreshold (or leave the whole config nil to disable compaction)")
	}
	return nil
}

// SummarizeResult is what one summarization attempt produced.
//
// A struct rather than extra return values, because [Summarizer] is implemented
// outside this module: a field added here is invisible to existing
// implementations, where a fourth return value would break every one of them.
// This interface is the part of compaction that cannot be walked back after
// release, so it is shaped for additions it has not needed yet.
//
// Returned by value, which is what keeps the states unambiguous. A pointer
// would add a nil result meaning neither "summarized" nor "declined", and it
// would leave a decline with nowhere to report what it spent -- the reason the
// three-value form was chosen in the first place. By value there is always a
// result, and the two states are told apart by Content alone.
type SummarizeResult struct {
	// Content is the summary, or nil for a decline.
	Content *genai.Content

	// Usage is the token usage the attempt cost, or nil when unknown.
	//
	// Meaningful on a decline and on a failure, not only on success: a
	// summarizer can spend a model call and get nothing usable back, and a
	// compaction that never succeeds is the most expensive one there is.
	Usage *genai.GenerateContentResponseUsageMetadata
}

// Summarizer condenses a range of events into a single piece of content.
//
// Implement it to control which parts of an event reach the summary and how the
// summary is produced. [LLMSummarizer] is the default implementation.
//
// An implementation returns only the summary. The framework builds the event
// that carries it, derives the range it covers from the events it handed over,
// and appends it. That division is deliberate: a summarizer that returned a
// whole event could also set the authorship, the state delta, an agent
// transfer, and the range of history to delete, none of which is summarizing.
type Summarizer interface {
	// SummarizeEvents summarizes events into one piece of content, with the
	// token usage the summary cost when that is known. The events passed in are
	// never modified.
	//
	// Returning a result with no content and no error is a decline: this range
	// was not summarized, the caller leaves history alone and carries on.
	// Returning an error is a failure, which is reported and traced. Reporting
	// a failure as a decline makes a summarizer that never succeeds look
	// identical to an idle one while the prompt keeps growing on every turn.
	//
	// Either may carry [SummarizeResult.Usage].
	//
	// ctx must be honored. An implementation that ignores it holds the turn
	// open for as long as it runs, and canceling the caller's context does not
	// cut it short, because the run does not return until this call does.
	// Post-invocation compaction is driven from a deferred call, so this
	// outlasts even a consumer that has stopped reading events. The framework
	// bounds the summarizer it installs by default and cannot bound one it is
	// handed, so an implementation that calls a model should carry its own
	// deadline.
	SummarizeEvents(ctx context.Context, events []*session.Event) (SummarizeResult, error)
}
