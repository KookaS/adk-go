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

// Package dynamicinstruction moves the per-turn text that built-in tools add to
// a model request out of the system instruction, so that provider prompt
// caches keep hitting.
//
// The preload_memory, load_artifacts and example tools add text that can
// change on every model call: memories found for the current query, the names
// of the saved artifacts, examples chosen for the query. By default that text
// is appended to the system instruction, which comes before the tools and the
// whole conversation in the prompt, so each change makes the provider's prompt
// cache miss for the rest of the request.
//
// With routing enabled, that text is sent instead as user contents placed just
// before the current user turn, or after the last function response when the
// model is continuing a tool call. The system instruction then stays the same
// from one call to the next. The added contents exist only in the request and
// are never stored in the session. Instructions, such as the artifact list,
// are wrapped in markers that tell the model they are not user speech;
// reference material, such as memories, is not.
//
// Enable routing by deriving the context passed to [runner.Runner.Run]:
//
//	ctx = dynamicinstruction.WithRouting(ctx)
//	for ev, err := range r.Run(ctx, userID, sessionID, msg, cfg) {
//		...
//	}
//
// Live runs ([runner.Runner.RunLive]) ignore the setting and keep the text in
// the system instruction, which a live session sends once per connection.
//
// With routing on, the last content a before-model callback or plugin sees can
// be the routed text rather than the user's message or a function response.
// The Anthropic model keeps its prompt-cache breakpoint in front of the routed
// contents. It recognizes them by identity, so a callback or plugin that
// replaces the request's contents with copies makes the breakpoint fall after
// the routed text again, so the next request misses the cache entry. Routing
// applies to every model; a model or proxy that rejects a user turn right after
// a function response should not be run with it.
//
// This follows the DYNAMIC_INSTRUCTION_ROUTING feature of adk-python, which is
// on by default there. ADK Go keeps it opt-in so that existing requests do not
// change. It also differs in two places: adk-python always sends preloaded
// memories as a user content, where ADK Go routes them only under this
// setting, and adk-python keeps examples in the system instruction, where ADK
// Go routes them too, because query-keyed examples break the cache the same
// way memories do.
//
// [runner.Runner.Run]: https://pkg.go.dev/google.golang.org/adk/v2/runner#Runner.Run
// [runner.Runner.RunLive]: https://pkg.go.dev/google.golang.org/adk/v2/runner#Runner.RunLive
package dynamicinstruction

import (
	"context"

	"google.golang.org/adk/v2/internal/dynamicinstruction"
)

// WithRouting returns a copy of ctx under which built-in tools send their
// per-turn text as user contents instead of appending it to the system
// instruction.
func WithRouting(ctx context.Context) context.Context {
	return dynamicinstruction.WithRouting(ctx)
}
