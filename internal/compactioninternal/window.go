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

package compactioninternal

import (
	"fmt"
	"slices"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/session"
)

// longestSelfContainedPrefix returns the longest prefix of events that is safe
// to summarize.
//
// A single left-to-right pass tracks "open" obligations keyed by call ID: a
// function call, or a request to the user, opens one; a function response
// with the same ID closes it. Responses are applied before calls within one
// event, so a response only ever closes an obligation opened by an earlier
// event. Summarizing is safe exactly at the points where nothing is open, so
// the prefix ending at the last such point is returned.
//
// The result is empty when the window never reaches a balanced point, which
// tells the caller to skip this compaction rather than strand a half-finished
// tool interaction. Without this, a summary could swallow a function call while
// leaving its response behind, which downstream prompt assembly rejects.
//
// The prefix is additionally pulled back off a timestamp tie. Compaction
// coverage is an inclusive timestamp range, so if the first excluded event
// shares a timestamp with the last included one, it would fall inside the
// summarized range without having been summarized, and disappear from the
// prompt. Cutting before the whole tied group keeps "summarized" and "covered"
// the same set.
func longestSelfContainedPrefix(events []*session.Event) []*session.Event {
	openIDs := make(map[string]struct{})
	safeLength := 0
	for i, ev := range events {
		for _, resp := range utils.FunctionResponses(utils.Content(ev)) {
			delete(openIDs, resp.ID)
		}
		for _, call := range utils.FunctionCalls(utils.Content(ev)) {
			openIDs[callObligationKey(call, i)] = struct{}{}
		}
		for id := range ev.Actions.RequestedToolConfirmations {
			openIDs[id] = struct{}{}
		}
		for id := range ev.Actions.RequestedAuthConfigs {
			openIDs[id] = struct{}{}
		}
		// A cut here is valid only if it is balanced and does not split a
		// group of events sharing a timestamp. Both conditions are checked at
		// the same point, and the longest such cut wins.
		//
		// Applying the tie trim afterwards, to the balanced length, is what
		// this used to do and it is not equivalent: the trim walks backwards
		// past every tied event without re-checking balance, so it could land
		// after a call and before its response. The summary then swallowed the
		// call, the response was left unpairable, and prompt assembly drops an
		// unpairable response silently, so the tool result reached the model
		// neither raw nor summarized. Three events reproduce it, call@t1,
		// response@t2, call2@t2, and ties are expected by construction because
		// storage truncates timestamps to microseconds.
		if len(openIDs) == 0 && tieSafeCut(events, i+1) {
			safeLength = i + 1
		}
	}
	return events[:safeLength]
}

// tieSafeCut reports whether cutting after length events splits a group that
// shares a timestamp.
//
// Compaction coverage is an inclusive timestamp range, so if the first excluded
// event shares a timestamp with the last included one it falls inside the
// summarized range without having been summarized, and disappears from the
// prompt. Cutting before the whole tied group keeps "summarized" and "covered"
// the same set.
func tieSafeCut(events []*session.Event, length int) bool {
	if length <= 0 || length >= len(events) {
		return true
	}
	return events[length-1].Timestamp.Before(events[length].Timestamp)
}

// callObligationKey returns the key a function call is tracked under while
// waiting for its response.
//
// An ID-less call gets a synthetic key that no response can match, so it stays
// open forever and the prefix is cut before it. FunctionCall.ID is optional and
// some providers omit it, and keying such a call on "" would let a single
// unrelated ID-less response close it, or -- worse, and what the earlier
// implementation did -- skip it entirely so the trim that protects every other
// call silently never fires. Refusing to summarize is the safe direction.
func callObligationKey(call *genai.FunctionCall, eventIndex int) string {
	if call.ID != "" {
		return call.ID
	}
	return fmt.Sprintf("\x00no-id\x00%d\x00%s", eventIndex, call.Name)
}

// LatestCompactionEventInScope is [LatestCompactionEvent] restricted to records
// belonging to one branch and isolation scope.
//
// Tail retention seeds each new window with the previous summary so history
// stays one rolling summary. Taking the latest record across every branch and
// then refusing it on a scope mismatch is not the same thing: when a sibling
// branch compacted more recently, the seed is dropped and this branch never
// rolls up its own earlier summary, so it accumulates a chain of them and the
// bound quietly stops applying to it. Nothing is lost, which is why it is easy
// to miss.
func LatestCompactionEventInScope(events []*session.Event, branch, isolationScope string) *session.Event {
	scoped := make([]*session.Event, 0, len(events))
	for _, ev := range events {
		if !hasCompaction(ev) || ev.Branch != branch || ev.IsolationScope != isolationScope {
			continue
		}
		scoped = append(scoped, ev)
	}
	return LatestCompactionEvent(scoped)
}

// LatestCompactionEvent returns the newest compaction event in events that no
// other compaction subsumes, or nil when events holds no compaction at all.
//
// A compaction is subsumed by a later one in the stream that stands in for
// every event it covers: a range containing its range with no hole it lacks,
// whatever the scope, or an identical range of the same branch and isolation
// scope. Two records of different scopes over one range therefore both stand
// unless the later one covers everything the earlier one covers.
//
// Ties are broken by stream position rather than by greatest end timestamp,
// because the summary written later saw more history and supersedes the earlier
// one even when both cover the same range.
func LatestCompactionEvent(events []*session.Event) *session.Event {
	// Records collected once: asking isCompactionSubsumed per record would
	// rescan the whole session each time.
	var at []int
	var recs []*session.Event
	for j, ev := range events {
		if hasCompaction(ev) {
			at = append(at, j)
			recs = append(recs, ev)
		}
	}
	var latest *session.Event
	for k, ev := range recs {
		i := at[k]
		// hasCompaction, not HasUsableSummary, deliberately. A record with no
		// usable content still marks how far compaction reached, so the next
		// window must start after it. Requiring content here would make the
		// next window re-summarize everything the broken record covered.
		// Substitution keys off the stronger predicate, which is what stops a
		// contentless record from standing in as conversation.
		if isSubsumedAmong(i, ev, at, recs) {
			continue
		}
		latest = ev
	}
	return latest
}

// isSubsumedAmong is isCompactionSubsumed against a pre-collected record list.
// at[k] is the position of recs[k] in the original event slice, and i is the
// position of self, the record being judged.
func isSubsumedAmong(i int, self *session.Event, at []int, recs []*session.Event) bool {
	rng := self.Actions.Compaction
	for k, other := range recs {
		j := at[k]
		// HasUsableSummary rather than hasCompaction: only a record carrying
		// usable content may evict another. Keying on the weaker predicate let
		// a contentless record subsume a real summary, destroying one already
		// paid for. Nothing then represented the range: the covered events fell
		// back to raw and the boundary calculation went on pointing at the
		// useless record.
		if j == i || !HasUsableSummary(other) {
			continue
		}
		o := other.Actions.Compaction
		// An identical range is decided by stream position alone, before the
		// coverage test below, and deliberately without comparing holes.
		//
		// Comparing them cannot work in both directions at once. The record
		// with more holes covers fewer events, so it never "stands in for
		// everything the other stood in for" and coversAllOf refuses it, while
		// the record with fewer holes always passes. Whichever way the
		// tiebreak is written, the fuller hole list loses, and that is the one
		// a correction carries: when an event is stored inside a range after
		// the summary was built, the only way to stop it being treated as
		// summarized is to write the same range again naming it.
		//
		// Position is the right answer because the later record is the better
		// informed one. What it costs is that events the loser covered and the
		// winner excludes fall back to raw, which is visible, and visible is
		// the safe direction. adk-python decides an identical range the same
		// way, by position, with no hole comparison at all.
		//
		// Only between records of one branch and isolation scope, which is
		// what a re-summarization or a correction is: every writer here builds
		// a record from one scope's events and gives it that scope, and a
		// correction copies its original's. Records of different scopes over
		// one range summarize different events, each naming the other's as
		// holes, so neither stands in for the other. Evicting by position
		// anyway discarded one, both scopes then counted as new for ever and
		// pinned every later window, and compaction stopped for the rest of
		// the session. Such records are judged by coverage below like any
		// other pair, which still lets one that does cover everything, an
		// adk-python record mixing branches say, evict the other when it is
		// the later one. An earlier record like that and a later scoped one
		// over the same range both stand, since only a later record evicts,
		// and the scoped events are summarized twice in the prompt. No writer
		// here produces the earlier record; a session carried over from
		// adk-python could, and duplicated text is the visible direction.
		if sameRange(o, rng) && sameScope(other, self) {
			// Later wins, and the holes of every record over this interval are
			// folded into whichever survives, so a correction cannot take its
			// straggler with it when it loses.
			//
			// This cannot tell a re-summarization from two independent
			// summaries of one scope that happen to span one instant.
			// Distinguishing them needs to know which events each record was
			// built from, and the record stores holes rather than membership,
			// deliberately, because membership grows with the conversation.
			// Preferring the later record keeps the documented property that a
			// re-summarized range never appears twice in one prompt, at the
			// cost of the rarer case where two records over one instant
			// describe different events.
			if j > i {
				return true
			}
			continue
		}
		// Subsuming means standing in for everything the other one stood in
		// for. Discarding a record whose events the survivor does not cover
		// would leave those events represented by nothing at all, which is the
		// failure this whole model exists to remove.
		if !coversAllOf(o, rng) {
			continue
		}
		// Only a later record may subsume an earlier one, which is the same
		// rule coverage uses.
		//
		// A summary never covers an event recorded after it, so a record that
		// sits earlier in the stream cannot stand in for anything appended
		// between the two, however much wider its timestamp range looks. Judging
		// this on timestamps alone let an earlier wide record evict a later
		// narrow one and then fail to cover the events that one had summarized,
		// which put them back in the prompt raw and, because selection and
		// assembly then disagreed about whether they were covered, left them
		// permanently uncompactable.
		if j > i {
			return true
		}
	}
	return false
}

// selectSlidingWindow returns the events a sliding-window compaction should
// summarize, or nil when there is nothing to compact yet.
//
// The window is taken from a slice of the event list, from the first event of
// the oldest invocation being compacted through the last event of the newest,
// and then narrowed to one branch and isolation scope by [pickScopedWindow].
// Compaction coverage is recorded as an inclusive timestamp range, so every
// event inside the range that the window leaves out has to be named as a hole,
// or the prompt builder drops it without it ever having been summarized.
// newSummaryEvent names those holes by identity against the whole session.
//
// Which invocations to cover is decided first, then the slice is taken. An
// invocation counts as new when it has any event after the most recent
// compaction boundary. Once interval new invocations exist, the window reaches
// back overlap further invocations so consecutive summaries share context.
//
// nil comes back when fewer than interval new invocations exist, or when no
// scope in the slice has a self-contained run holding an uncovered event.
func selectSlidingWindow(events []*session.Event, interval, overlap int) []*session.Event {
	if interval <= 0 {
		return nil
	}

	// Invocations in first-seen order, and whether each still holds anything no
	// summary stands in for. hasCompaction rather than HasUsableSummary: an
	// event declaring a compaction is bookkeeping even when its content is
	// unusable, and must never be counted as a conversational invocation.
	//
	// Asking what is covered, rather than comparing against the newest
	// compaction's end timestamp, is what stops a stall. A window is narrowed to
	// one branch and one isolation scope, and when the branch changes inside an
	// invocation the recorded end stops short of that invocation's last event.
	// Every later turn then saw the same invocation as new, recomputed a
	// byte-identical window, and paid for a model call that changed nothing.
	// Forking a child branch inside one invocation is the ordinary multi-agent
	// shape, so this was not an edge case. Coverage moves forward on each pass
	// even when the cut does not reach the end of a turn.
	var order []string
	isNew := make(map[string]bool)
	cover := newCoverIndex(events)
	stuck := uncoverableEvents(events, cover)
	for i, ev := range events {
		if hasCompaction(ev) || ev.InvocationID == "" {
			continue
		}
		if _, ok := isNew[ev.InvocationID]; !ok {
			order = append(order, ev.InvocationID)
			isNew[ev.InvocationID] = false
		}
		if !cover.coversAfter(i, ev) && !stuck[ev] {
			isNew[ev.InvocationID] = true
		}
	}

	firstNew := -1
	newCount := 0
	for i, id := range order {
		if isNew[id] {
			if firstNew < 0 {
				firstNew = i
			}
			newCount++
		}
	}
	if firstNew < 0 || newCount < interval {
		return nil
	}

	// Cover at most interval new invocations, rather than running to the end of
	// the session.
	//
	// Uncapped, the window is O(session) instead of O(interval): the first
	// compaction after enabling the feature on an existing deployment would
	// hand a whole live conversation to one model call, which can exceed the
	// summarizer's own context limit. It also compounds, because a summarizer
	// error records nothing, so the next turn recomputes from the same start
	// over a strictly larger window and is more likely to fail again. Capping
	// makes a retry the same size as the attempt that failed, and drains any
	// backlog one bounded window per pass.
	// The end is the interval-th invocation that still needs summarizing, not
	// the interval-th invocation outright.
	//
	// Counting covered ones lets a single invocation that can never be
	// compacted, a call awaiting approval being the ordinary case, pin the
	// start and hold the end one step behind it for ever. The interval means
	// "this many turns of new conversation", so covered turns should not spend
	// it.
	newPositions := make([]int, 0, newCount)
	for i, id := range order {
		if isNew[id] {
			newPositions = append(newPositions, i)
		}
	}
	startID := order[max(0, firstNew-overlap)]
	endID := order[newPositions[min(len(newPositions)-1, interval-1)]]

	// Where each invocation sits in the sequence, so an already-summarized
	// event can be told apart from one deliberately pulled back by overlap.
	// Overlap re-summarizes whole earlier invocations on purpose, and those all
	// sit before firstNew.
	position := make(map[string]int, len(order))
	for i, id := range order {
		position[id] = i
	}
	// skip reports whether an event stays out of the window: one no summary can
	// cover, one kept raw with such an event (its tool-call partner, or an
	// event sharing that partner's instant, transitively), or one already
	// summarized within the new invocations.
	//
	// Uncoverable events stay raw whatever is chosen, so summarizing them only
	// repeats them. Behind a pending call, which pins the start of the slice,
	// the same uncoverable event was sent to the summarizer again on every
	// turn, and each new summary spanned back to it and named one more hole.
	skip := func(idx int, ev *session.Event) bool {
		return stuck[ev] || position[ev.InvocationID] >= firstNew && cover.coversAfter(idx, ev)
	}

	// Slice from the first uncovered event of startID through the last of
	// endID. Events in between are included whatever they are, including ones
	// with no invocation ID.
	//
	// Skipping what is already summarized within the new invocations is the
	// other half of the stall: an invocation left partly compacted by a scope
	// cut would be re-sliced from the same place on the next pass, the same cut
	// would fall in the same spot, and the window would never move. Events an
	// overlap deliberately pulls back are not skipped, since re-summarizing
	// them is the whole point of overlap.
	// Bounded by where the chosen invocations sit in the sequence, not by the
	// last live event of endID specifically.
	//
	// Anchoring on endID could put first past last and return nil for ever.
	// endID resolves from firstNew, which does not move while nothing is
	// compacted, so once that invocation is fully covered, or its last live
	// event precedes startID's first, every later turn recomputed the same
	// empty answer. Silently: an empty window is indistinguishable from
	// "nothing to do yet". Reached by an ordinary pending tool confirmation,
	// where a paused run reuses its invocation ID, as well as by a
	// late-resuming invocation, and it did not recover when the tool answered.
	endPos := position[endID]
	first, last := -1, -1
	for i, ev := range events {
		if hasCompaction(ev) || skip(i, ev) {
			continue
		}
		pos, known := position[ev.InvocationID]
		if !known {
			continue
		}
		if first < 0 && pos >= position[startID] {
			first = i
		}
		if pos <= endPos {
			last = i
		}
	}
	if first < 0 || last < first {
		return nil
	}

	window := make([]*session.Event, 0, last-first+1)
	// Events in the window no summary stands in for yet, as opposed to ones
	// overlap pulled back.
	uncovered := make(map[*session.Event]bool)
	for off, ev := range events[first : last+1] {
		// Prior summaries are bookkeeping rather than conversation, and an
		// event a summary already stands in for is not re-summarized unless
		// overlap asked for it. Summaries themselves are never re-summarized,
		// so a sliding-window compaction is a constant-factor reduction rather
		// than a bound; tail retention is what bounds prompt growth.
		if hasCompaction(ev) || skip(first+off, ev) {
			continue
		}
		window = append(window, ev)
		if !cover.coversAfter(first+off, ev) {
			uncovered[ev] = true
		}
	}
	return pickScopedWindow(window, uncovered)
}

// UncoveredEvents counts the events of sess that no stored summary stands in
// for, with the coverage test selection uses. Unlike selection's count of new
// invocations it includes the events selection keeps raw, which no summary
// lowers it by, and events with no invocation ID, which a summary does cover.
// Either way a stored summary that does not lower it covered nothing new.
func UncoveredEvents(sess session.Session) int {
	if sess == nil {
		return 0
	}
	events := collect(sess)
	cover := newCoverIndex(events)
	n := 0
	for i, ev := range events {
		if !hasCompaction(ev) && !cover.coversAfter(i, ev) {
			n++
		}
	}
	return n
}

// uncoverableEvents returns the uncovered events selection keeps raw.
//
// An event is stuck when no scoped summary can cover it: it shares its
// invocation and microsecond with an event of another branch or isolation
// scope (a tie), or it is an uncovered call whose response sits on another
// scope, which no single scoped summary can hold together. Stuck spreads
// along links between calls and responses: every uncovered partner of a
// stuck event is stuck, and so is every uncovered event sharing a stuck
// event's instant, since a summary naming the stuck one as a hole would
// exclude those too. The rule applies again to what that adds, until the set
// stops growing. A covered event is already summarized and passes nothing
// on. Events with no invocation ID take part like any other.
//
// Which response answers which call is approximated by the ID alone, in any
// scope, per group: the calls of an ID since the count of its unanswered
// calls was last zero. A response is linked to every call of the open group,
// including those another response already answered, since nothing tells
// which call each response answers when an ID is reused while open, and to
// the calls carried into the group. A call from another invocation while the
// ID is open starts a new group and carries the old group's calls into it,
// so one call an interrupted run left unanswered does not fold every later
// reuse of its ID into one exchange. With no group open, a surplus response
// is linked to the calls of the group that last closed, carried ones
// included, and to the long-running calls of earlier groups still waiting
// for their final result, since a long-running tool answers once with a
// placeholder and again with the result, possibly after another turn reused
// the ID. The first surplus response consumes the waiting calls.
//
// So an exchange is kept raw whole only as far as these links reach. A call
// with no ID is linked to nothing, so its response may be summarized while
// it stays raw. A long-running call whose final result arrives outside the
// links may stay raw while that result is summarized: when the result
// arrives while another call has its ID open, when the call was carried into
// a group rather than opened in it, when an earlier surplus response already
// consumed the waiting calls, and when a newer group of its ID has closed
// since. Each needs a call ID reused while the long-running call waits.
//
// Linking too much only keeps more raw. Parallel branches reusing an open ID
// are linked across scopes, so their exchanges stay raw even when nothing is
// tied, and one unanswered tied call keeps every later exchange of its ID in
// the same invocation raw with it, until another invocation reuses the ID.
//
// A hole is keyed by invocation and timestamp, with no branch, and is matched
// at microsecond precision. A summary of one scope names the other scope's
// event as a hole, and that hole matches the summary's own event too, so the
// summary covers neither. Selection counted both as new, chose them again on
// the next pass, and the runner spent every pass of every turn re-summarizing
// them while the turns behind them stayed raw. Ties are ordinary: the SQL
// backend stores microseconds, and parallel nodes of one invocation write
// events within the same one. The other scope's event counts even when a
// summary already covers it, because the new summary still names it.
//
// These events are kept out of every window and stay raw, which is visible
// rather than lost. Keeping a tied call out while its response was summarized
// left the call raw with its answer gone, and prompt assembly then drops an
// unanswered call, so the pair vanished from the prompt; the partner is kept
// out with it. Adding the branch to a hole reference would let them be
// covered, and needs a change to session.EventRef.
func uncoverableEvents(events []*session.Event, cover coverIndex) map[*session.Event]bool {
	type instant struct {
		invocation string
		at         int64
	}
	instantOf := func(ev *session.Event) instant {
		return instant{ev.InvocationID, ev.Timestamp.Truncate(refResolution).UnixNano()}
	}
	type scopeKey struct{ branch, isolation string }
	scopes := make(map[instant][]scopeKey)
	uncovered := make(map[instant][]*session.Event)
	isUncovered := make(map[*session.Event]bool)
	// Exchanges are grouped per ID as the events go by. group holds the calls
	// since the count of unanswered ones, open, was last zero; a response is
	// linked to the whole group, then lowers the count. When the count
	// reaches zero the group is closed: closed keeps every call its last
	// response was linked to, and the group's own long-running calls join
	// waiting. A surplus response is linked to closed and to waiting, and
	// consumes waiting. Responses are applied before an event's own
	// obligations.
	//
	// A call from another invocation while the ID is open starts a new group.
	// The old group's calls are linked to the next response and, through
	// closed, to surplus responses after the new group closes, until a later
	// group of the ID closes.
	//
	// Keyed by the bare ID, not by scope: a graph workflow's function
	// response reaches the root on branch "", away from its call.
	partners := make(map[*session.Event][]*session.Event)
	group := make(map[string][]*session.Event)
	open := make(map[string]int)
	groupInv := make(map[string]string)
	carried := make(map[string][]*session.Event)
	closed := make(map[string][]*session.Event)
	waiting := make(map[string][]*session.Event)
	type link struct{ call, resp *session.Event }
	var crossScope []link
	// Events with no invocation ID count too. Their holes are keyed by "" and
	// the timestamp, so they tie like any other, and one can answer a tied
	// call.
	for i, ev := range events {
		if hasCompaction(ev) {
			continue
		}
		k := instantOf(ev)
		if s := (scopeKey{ev.Branch, ev.IsolationScope}); !slices.Contains(scopes[k], s) {
			scopes[k] = append(scopes[k], s)
		}
		if !cover.coversAfter(i, ev) {
			uncovered[k] = append(uncovered[k], ev)
			isUncovered[ev] = true
		}
		for _, resp := range utils.FunctionResponses(utils.Content(ev)) {
			id := resp.ID
			var calls []*session.Event
			if open[id] > 0 {
				calls = slices.Clone(group[id])
			} else {
				calls = append(slices.Clone(closed[id]), waiting[id]...)
				delete(waiting, id)
			}
			calls = append(calls, carried[id]...)
			delete(carried, id)
			for _, call := range calls {
				if call.Branch != ev.Branch || call.IsolationScope != ev.IsolationScope {
					crossScope = append(crossScope, link{call, ev})
				}
				partners[call] = append(partners[call], ev)
				partners[ev] = append(partners[ev], call)
			}
			if open[id] == 0 {
				continue
			}
			if open[id]--; open[id] == 0 {
				closed[id] = calls
				for _, call := range group[id] {
					if slices.Contains(call.LongRunningToolIDs, id) {
						waiting[id] = append(waiting[id], call)
					}
				}
				delete(group, id)
			}
		}
		for _, id := range obligationIDs(ev) {
			if open[id] > 0 && groupInv[id] != ev.InvocationID {
				carried[id] = append(carried[id], group[id]...)
				delete(group, id)
				open[id] = 0
			}
			group[id] = append(group[id], ev)
			groupInv[id] = ev.InvocationID
			open[id]++
		}
	}

	var queue []instant
	for k, s := range scopes {
		if len(s) > 1 {
			queue = append(queue, k)
		}
	}
	// The uncovered call of a cross-scope link, even when its response is
	// already summarized: a call whose response sits on another scope never
	// enters a self-contained run of its own scope, so left eligible it would
	// stay uncovered and pin every later window. Its responses follow it in
	// through partners. A response whose call is summarized is not seeded:
	// recovery restores only long-running calls, so kept raw it would be an
	// answer with no call, which prompt assembly drops.
	for _, l := range crossScope {
		if isUncovered[l.call] {
			queue = append(queue, instantOf(l.call))
		}
	}
	done := make(map[instant]bool)
	stuck := make(map[*session.Event]bool)
	for len(queue) > 0 {
		k := queue[len(queue)-1]
		queue = queue[:len(queue)-1]
		if done[k] {
			continue
		}
		done[k] = true
		for _, ev := range uncovered[k] {
			stuck[ev] = true
			for _, partner := range partners[ev] {
				// A covered partner is already summarized and stays so.
				if isUncovered[partner] {
					queue = append(queue, instantOf(partner))
				}
			}
		}
	}
	return stuck
}

// obligationIDs returns the IDs of the calls and user requests ev opens, the
// ones a later function response answers. An ID-less call is left out.
// Compaction never pairs one, since callObligationKey keeps it open, and
// pairing it with the last ID-less response the way prompt assembly does would
// tie unrelated ID-less exchanges together and keep them raw as well.
func obligationIDs(ev *session.Event) []string {
	var out []string
	for _, call := range utils.FunctionCalls(utils.Content(ev)) {
		if call.ID != "" {
			out = append(out, call.ID)
		}
	}
	for id := range ev.Actions.RequestedToolConfirmations {
		out = append(out, id)
	}
	for id := range ev.Actions.RequestedAuthConfigs {
		out = append(out, id)
	}
	return out
}

// pickScopedWindow returns the events of window that one summary should cover:
// those of a single branch and isolation scope, trimmed to a self-contained
// run that holds at least one event in uncovered. It returns nil when no scope
// has such a run.
//
// A summary inherits the branch and isolation scope of what it covers, so what
// it covers has to be homogeneous in both. A slice of a multi-agent session
// routinely spans branches, and summarizing across one would fold a
// sub-agent's content into a summary visible to the parent, defeating the
// filters that keep those separate.
//
// The window is filtered to one scope rather than cut where the scope first
// changes. Cutting left a turn that fans out to parallel nodes in as many
// pieces as it has scope changes, and one summary per turn removed fewer
// pieces than each turn added, so the backlog grew for the life of the
// session. Filtering covers every event of the scope across the whole
// interval in one summary, and the events of other scopes inside its range are
// recorded as holes, so they stay raw until a summary of their own scope
// covers them.
//
// Scopes are tried in the order they first appear, and a scope whose events
// cannot be summarized yet, such as one awaiting a tool confirmation, does not
// stop the others. A run holding only events overlap pulled back is refused:
// summarizing it again changes nothing, and the caller would pay for it on
// every pass.
//
// adk-python has no equivalent: its sliding window leaves branches mixed in one
// summary and drops isolated events (apps/compaction.py,
// _run_compaction_for_sliding_window_config).
func pickScopedWindow(window []*session.Event, uncovered map[*session.Event]bool) []*session.Event {
	type scopeKey struct{ branch, isolation string }
	var keys []scopeKey
	for _, ev := range window {
		if key := (scopeKey{ev.Branch, ev.IsolationScope}); !slices.Contains(keys, key) {
			keys = append(keys, key)
		}
	}
	hasUncovered := func(run []*session.Event) bool {
		return slices.ContainsFunc(run, func(ev *session.Event) bool { return uncovered[ev] })
	}
	for _, key := range keys {
		var scoped []*session.Event
		for _, ev := range window {
			if ev.Branch == key.branch && ev.IsolationScope == key.isolation {
				scoped = append(scoped, ev)
			}
		}
		// A prefix can stop inside the overlap, before the first uncovered
		// event, when that event opens a call nothing has answered. That head
		// is blocked as surely as an empty prefix, so it gets the same step
		// past it, and the step keeps going past any tail that again holds
		// only overlap, such as a finished tool exchange before the blocked
		// call.
		run := longestSelfContainedPrefix(scoped)
		if !hasUncovered(run) {
			run = skipBlockedHeadUntil(scoped, hasUncovered)
		}
		if hasUncovered(run) {
			return run
		}
	}
	return nil
}

// trimToOneScope cuts the window at the first event whose branch or isolation
// scope differs from the first event's.
func trimToOneScope(window []*session.Event) []*session.Event {
	if len(window) == 0 {
		return window
	}
	branch, scope := window[0].Branch, window[0].IsolationScope
	for i, ev := range window {
		if ev.Branch != branch || ev.IsolationScope != scope {
			return window[:i]
		}
	}
	return window
}

// skipBlockedHead handles a window whose very first events hold a function call
// that never got a response, which leaves no self-contained prefix at all.
//
// A tool awaiting human approval, or one whose backend died, blocks the head of
// the window permanently. Because the window is anchored to the last compaction
// boundary, that call stays at the head on every later attempt, so compaction
// would stop for the rest of the session and, since "no prefix" and "not enough
// invocations yet" both come back as nil, do so silently. Long tool-using
// sessions are exactly the ones compaction exists for.
//
// So instead of giving up, step past the blocked head and summarize the longest
// self-contained run that follows. The blocked call and everything before it
// stay raw and visible, which is what a pending call needs anyway. The summary
// is a contiguous later range, so the coverage invariant still holds.
//
// A run that answers a call left behind in the skipped head is refused.
// longestSelfContainedPrefix only tracks obligations opened inside the slice it
// is given, so a response whose call sits earlier looks unremarkable to it: the
// response would be summarized while its call stayed raw, and the model would
// be shown a call it had already answered with the answer gone. Refusing every
// unmatched response instead would be too strong, and would stall the ordinary
// long-running-tool resume, where the call is behind the compaction boundary
// and legitimately already summarized. The distinction is whether the call is
// in the head this function chose to skip.
//
// nil still comes back when nothing after the blockage is self-contained
// either.
func skipBlockedHead(window []*session.Event) []*session.Event {
	return skipBlockedHeadUntil(window, nil)
}

// skipBlockedHeadUntil is [skipBlockedHead] returning the first tail accept
// approves rather than the first usable one. A nil accept approves any.
func skipBlockedHeadUntil(window []*session.Event, accept func([]*session.Event) bool) []*session.Event {
	for start := 1; start < len(window); start++ {
		// Resume just after an event that changed the set of open obligations,
		// so the scan is over boundaries that matter rather than every offset.
		//
		// A response counts, not only a call. One model turn emitting a call to
		// an ordinary tool alongside one to a long-running tool is the standard
		// long-running shape, and the resume point that works there is the one
		// just after the ordinary tool's response: the head then holds that call
		// and its answer, only the long-running call is still open, and the tail
		// answers nothing. Resuming only after an event that opened an
		// obligation could never reach it, so every candidate had the response
		// in the tail with its call open in the head, all of them were refused,
		// and nothing after the blockage was compacted again.
		prev := window[start-1]
		if len(utils.FunctionCalls(utils.Content(prev))) == 0 &&
			len(utils.FunctionResponses(utils.Content(prev))) == 0 &&
			len(prev.Actions.RequestedToolConfirmations) == 0 &&
			len(prev.Actions.RequestedAuthConfigs) == 0 {
			continue
		}
		tail := longestSelfContainedPrefix(window[start:])
		if len(tail) == 0 {
			continue
		}
		if answersAnyOf(tail, openCallIDs(window[:start])) {
			continue
		}
		if accept != nil && !accept(tail) {
			continue
		}
		return tail
	}
	return nil
}

// openCallIDs returns the call IDs opened by events and not answered by them.
func openCallIDs(events []*session.Event) map[string]struct{} {
	open := make(map[string]struct{})
	for i, ev := range events {
		for _, resp := range utils.FunctionResponses(utils.Content(ev)) {
			delete(open, resp.ID)
		}
		for _, call := range utils.FunctionCalls(utils.Content(ev)) {
			open[callObligationKey(call, i)] = struct{}{}
		}
		for id := range ev.Actions.RequestedToolConfirmations {
			open[id] = struct{}{}
		}
		for id := range ev.Actions.RequestedAuthConfigs {
			open[id] = struct{}{}
		}
	}
	return open
}

// answersAnyOf reports whether events answer any of the given call IDs.
func answersAnyOf(events []*session.Event, ids map[string]struct{}) bool {
	if len(ids) == 0 {
		return false
	}
	for _, ev := range events {
		for _, resp := range utils.FunctionResponses(utils.Content(ev)) {
			if _, ok := ids[resp.ID]; ok {
				return true
			}
		}
	}
	return false
}

// coversAllOf reports whether a stands in for every event b does.
//
// a's range has to contain b's, and a must not exclude anything b covers.
// Discarding a record whose events the survivor does not cover would leave
// those events represented by nothing at all, which is the failure this whole
// model exists to remove.
func coversAllOf(a, b *session.EventCompaction) bool {
	if a == nil || b == nil {
		return false
	}
	if a.StartTimestamp.After(b.StartTimestamp) || a.EndTimestamp.Before(b.EndTimestamp) {
		return false
	}
	for _, ref := range a.ExcludedEvents {
		// Only a hole inside b's own range is a question. b never spanned the
		// events outside it, so it had nothing to say about them and could not
		// have named them however correct it was. Asking anyway made the test
		// impossible to satisfy for a strictly wider record, which is the case
		// subsumption exists for: nothing was ever absorbed, both summaries
		// materialized, and the prompt came out larger than with no compaction.
		// Compared at the resolution holes are matched at, not at the raw one.
		// excludes truncates before matching, so a reference a few hundred
		// nanoseconds outside b's bounds still names an event that truncates
		// inside them. Filtering it out here let b be discarded by a record
		// that excludes an event b covered.
		refAt := ref.Timestamp.Truncate(refResolution)
		if refAt.Before(b.StartTimestamp.Truncate(refResolution)) || refAt.After(b.EndTimestamp.Truncate(refResolution)) {
			continue
		}
		// An event a leaves out is fine only if b leaves it out too.
		if !namesHole(b, ref) {
			return false
		}
	}
	return true
}

// namesHole reports whether rng excludes the event ref names.
//
// The same comparison excludes uses, and for the same reason. slices.Contains
// compares EventRef with ==, which on the time.Time inside it compares the wall
// clock, the monotonic reading and the *Location pointer rather than the
// instant. Two references to one event stop matching when either has been
// through a store: a round trip drops the monotonic reading, and a backend that
// returns a different timezone changes the pointer. Both name the same instant
// and neither is wrong.
func namesHole(rng *session.EventCompaction, ref session.EventRef) bool {
	at := ref.Timestamp.Truncate(refResolution)
	for _, other := range rng.ExcludedEvents {
		if other.InvocationID == ref.InvocationID && other.Timestamp.Truncate(refResolution).Equal(at) {
			return true
		}
	}
	return false
}

// sameRange reports whether two records cover the identical interval.
func sameRange(a, b *session.EventCompaction) bool {
	return a.StartTimestamp.Equal(b.StartTimestamp) && a.EndTimestamp.Equal(b.EndTimestamp)
}

// sameScope reports whether two events share a branch and isolation scope.
func sameScope(a, b *session.Event) bool {
	return a.Branch == b.Branch && a.IsolationScope == b.IsolationScope
}
