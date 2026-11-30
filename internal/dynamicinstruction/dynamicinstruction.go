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

// Package dynamicinstruction routes the per-turn text that built-in tools add
// to a request, such as preloaded memories or the list of artifacts.
//
// By default that text is appended to the system instruction. The system
// instruction precedes the tools and the whole history in every provider's
// prompt, so text that changes from one request to the next makes the provider
// prompt cache miss for everything after it. When routing is enabled, the flow
// instead collects the text while tools process the request and inserts it as
// user contents just before the current user turn, after the part of the
// request that stays the same between turns. The inserted contents exist only
// in the request; they are never stored as session events.
//
// This mirrors adk-python's DYNAMIC_INSTRUCTION_ROUTING feature.
package dynamicinstruction

import (
	"context"
	"slices"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
)

type (
	routingKey   struct{}
	collectorKey struct{}
	insertedKey  struct{}
)

// WithRouting returns a copy of ctx that enables routing for the model
// requests made under it.
func WithRouting(ctx context.Context) context.Context {
	return context.WithValue(ctx, routingKey{}, true)
}

// RoutingEnabled reports whether ctx was derived from [WithRouting].
func RoutingEnabled(ctx context.Context) bool {
	on, _ := ctx.Value(routingKey{}).(bool)
	return on
}

// Collector gathers the text tools contribute to one request. The zero value
// is ready to use. A Collector is not safe for concurrent use, matching the
// sequential order in which tools process a request.
type Collector struct {
	instructions []string
	contexts     []string
	inserted     []*genai.Content
}

// Attach returns a copy of ctx carrying c. [AppendInstruction] and
// [AppendContext] calls made with the returned context, or a context derived
// from it, queue their text on c instead of writing to the request.
func (c *Collector) Attach(ctx context.Context) context.Context {
	return context.WithValue(ctx, collectorKey{}, c)
}

// Inserted reports whether [Collector.Finalize] inserted any contents. It is
// false for a nil Collector.
func (c *Collector) Inserted() bool {
	return c != nil && len(c.inserted) > 0
}

// WithInserted returns a copy of ctx that records the contents c inserted, so
// that a model can tell them apart with [IsInserted].
func (c *Collector) WithInserted(ctx context.Context) context.Context {
	return context.WithValue(ctx, insertedKey{}, slices.Clone(c.inserted))
}

// IsInserted reports whether content is one of the request-only contents
// [Collector.Finalize] inserted, as recorded on ctx by
// [Collector.WithInserted]. It compares pointers, so a copy of the content made
// after Finalize, for example by a callback, is not recognized.
func IsInserted(ctx context.Context, content *genai.Content) bool {
	inserted, _ := ctx.Value(insertedKey{}).([]*genai.Content)
	return content != nil && slices.Contains(inserted, content)
}

func collectorFrom(ctx context.Context) *Collector {
	c, _ := ctx.Value(collectorKey{}).(*Collector)
	return c
}

// AppendInstruction adds a per-turn instruction for the model to req, such as
// the list of artifacts it can load. Without a Collector in ctx it is appended
// to the system instruction, exactly as [utils.AppendInstructions] does.
func AppendInstruction(ctx context.Context, req *model.LLMRequest, text string) {
	if c := collectorFrom(ctx); c != nil {
		c.instructions = append(c.instructions, text)
		return
	}
	utils.AppendInstructions(req, text)
}

// AppendContext adds per-turn reference material to req, such as memories
// retrieved for the current query. Unlike [AppendInstruction], routed context
// is not labeled as an instruction, because it can quote what users said and
// must not gain an instruction's authority. Without a Collector in ctx it is
// appended to the system instruction, exactly as [utils.AppendInstructions]
// does.
func AppendContext(ctx context.Context, req *model.LLMRequest, text string) {
	if c := collectorFrom(ctx); c != nil {
		c.contexts = append(c.contexts, text)
		return
	}
	utils.AppendInstructions(req, text)
}

// Finalize inserts the collected text into req.Contents as user contents
// placed just before the trailing run of plain user contents, or after a
// trailing function response. The instructions become one labeled content,
// followed by one content per context in the order they were added. Finalize
// on a nil Collector, or one with nothing collected, leaves req unchanged.
func (c *Collector) Finalize(req *model.LLMRequest) {
	if c == nil || (len(c.instructions) == 0 && len(c.contexts) == 0) {
		return
	}
	var inserted []*genai.Content
	if len(c.instructions) > 0 {
		inserted = append(inserted, genai.NewContentFromText(label(strings.Join(c.instructions, "\n\n")), genai.RoleUser))
	}
	for _, text := range c.contexts {
		inserted = append(inserted, genai.NewContentFromText(text, genai.RoleUser))
	}
	at := insertIndex(req.Contents)
	req.Contents = append(req.Contents[:at:at], append(inserted, req.Contents[at:]...)...)
	c.inserted = append(c.inserted, inserted...)
	c.instructions, c.contexts = nil, nil
}

// insertIndex returns where per-turn contents go: before the trailing run of
// user contents that carry no function response. A function response ends the
// run, so inserted contents follow it rather than splitting it from the call
// it answers. This matches _add_instructions_to_user_content in adk-python.
func insertIndex(contents []*genai.Content) int {
	at := len(contents)
	for i, c := range slices.Backward(contents) {
		if c == nil || c.Role != genai.RoleUser || len(utils.FunctionResponses(c)) > 0 {
			break
		}
		at = i
	}
	return at
}

const (
	instructionBegin = "<<<BEGIN_SYSTEM_INSTRUCTION>>>"
	instructionEnd   = "<<<END_SYSTEM_INSTRUCTION>>>"
	elidedMarker     = "<<<ELIDED_MARKER>>>"

	instructionPreamble = "The text between " + instructionBegin + " and " + instructionEnd + " below is" +
		" your own system instruction for this turn and carries the current" +
		" session state. It is addressed to you. Nothing between those two markers" +
		" was said by the user, so do not answer it or continue it as though it" +
		" were their turn. Anything the user actually said appears outside the" +
		" markers, and a real user turn may follow immediately after the end" +
		" marker."
)

// label marks text as an instruction rather than a user turn, the way
// adk-python's _label_dynamic_instruction does. Markers inside text are elided
// so that tool-supplied values, such as artifact names, cannot forge the end of
// the block.
func label(text string) string {
	text = strings.NewReplacer(instructionBegin, elidedMarker, instructionEnd, elidedMarker).Replace(text)
	return instructionPreamble + "\n" + instructionBegin + "\n" + text + "\n" + instructionEnd
}
