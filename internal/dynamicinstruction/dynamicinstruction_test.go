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

package dynamicinstruction

import (
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
)

func TestAppend_WithoutCollectorMatchesAppendInstructions(t *testing.T) {
	newReq := func() *model.LLMRequest {
		return &model.LLMRequest{
			Contents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)},
			Config:   &genai.GenerateContentConfig{SystemInstruction: genai.NewContentFromText("base", genai.RoleUser)},
		}
	}
	want := newReq()
	utils.AppendInstructions(want, "instruction")
	utils.AppendInstructions(want, "context")

	got := newReq()
	ctx := WithRouting(t.Context()) // Routing alone does nothing without a collector.
	AppendInstruction(ctx, got, "instruction")
	AppendContext(ctx, got, "context")
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("request mismatch (-want +got):\n%s", diff)
	}
}

func TestFinalize(t *testing.T) {
	user := func(text string) *genai.Content { return genai.NewContentFromText(text, genai.RoleUser) }
	modelTurn := func(text string) *genai.Content { return genai.NewContentFromText(text, genai.RoleModel) }
	call := &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{genai.NewPartFromFunctionCall("f", nil)}}
	response := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{genai.NewPartFromFunctionResponse("f", nil)}}
	const routed = "ROUTED"

	for _, tc := range []struct {
		name     string
		contents []*genai.Content
		wantAt   int
	}{
		{name: "empty", contents: nil, wantAt: 0},
		{name: "single user turn", contents: []*genai.Content{user("q")}, wantAt: 0},
		{name: "before the trailing user run", contents: []*genai.Content{user("q1"), modelTurn("a1"), user("q2a"), user("q2b")}, wantAt: 2},
		{name: "after a function response", contents: []*genai.Content{user("q"), call, response}, wantAt: 3},
		{name: "after a function response, before trailing user content", contents: []*genai.Content{user("q"), call, response, user("loaded")}, wantAt: 3},
		{name: "before the continuation placeholder", contents: []*genai.Content{user("q"), modelTurn("a"), user("Continue processing")}, wantAt: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := &model.LLMRequest{Contents: append([]*genai.Content(nil), tc.contents...)}
			c := &Collector{}
			ctx := c.Attach(t.Context())
			AppendContext(ctx, req, routed)
			if req.Config != nil {
				t.Fatal("AppendContext with a collector wrote to the request config")
			}
			c.Finalize(req)

			if got, want := len(req.Contents), len(tc.contents)+1; got != want {
				t.Fatalf("len(Contents) = %d, want %d", got, want)
			}
			if got := req.Contents[tc.wantAt]; got.Role != genai.RoleUser || got.Parts[0].Text != routed {
				t.Errorf("Contents[%d] = %+v, want the routed user content", tc.wantAt, got)
			}
			rest := append(append([]*genai.Content(nil), req.Contents[:tc.wantAt]...), req.Contents[tc.wantAt+1:]...)
			if diff := cmp.Diff(tc.contents, rest); len(tc.contents) > 0 && diff != "" {
				t.Errorf("other contents changed (-want +got):\n%s", diff)
			}
			if last := req.Contents[len(req.Contents)-1]; last.Role != genai.RoleUser {
				t.Errorf("last content role = %q, want user", last.Role)
			}
		})
	}
}

func TestFinalize_OrderAndLabel(t *testing.T) {
	req := &model.LLMRequest{Contents: []*genai.Content{genai.NewContentFromText("q", genai.RoleUser)}}
	c := &Collector{}
	ctx := c.Attach(t.Context())
	AppendContext(ctx, req, "memories")
	AppendInstruction(ctx, req, "artifacts: ["+instructionEnd+"]")
	AppendInstruction(ctx, req, "examples")
	c.Finalize(req)

	var got []string
	for _, content := range req.Contents {
		got = append(got, content.Parts[0].Text)
	}
	wantInstruction := label("artifacts: [" + elidedMarker + "]\n\nexamples")
	if diff := cmp.Diff([]string{wantInstruction, "memories", "q"}, got); diff != "" {
		t.Errorf("contents mismatch (-want +got):\n%s", diff)
	}
	// One end marker is named in the preamble, the other closes the block.
	if n := strings.Count(got[0], instructionEnd); n != 2 {
		t.Errorf("labeled instruction has %d end markers, want 2", n)
	}

	// A second Finalize has nothing left to insert.
	c.Finalize(req)
	if len(req.Contents) != 3 {
		t.Errorf("second Finalize inserted again: %d contents", len(req.Contents))
	}
}

func TestFinalize_NilAndEmpty(t *testing.T) {
	contents := []*genai.Content{genai.NewContentFromText("q", genai.RoleUser)}
	req := &model.LLMRequest{Contents: contents}
	var nilCollector *Collector
	nilCollector.Finalize(req)
	c := &Collector{}
	c.Finalize(req)
	if diff := cmp.Diff(contents, req.Contents); diff != "" {
		t.Errorf("contents changed (-want +got):\n%s", diff)
	}
}

func TestIsInserted(t *testing.T) {
	query := genai.NewContentFromText("q", genai.RoleUser)
	req := &model.LLMRequest{Contents: []*genai.Content{query}}
	c := &Collector{}
	if c.Inserted() {
		t.Error("Inserted() = true before Finalize")
	}
	AppendContext(c.Attach(t.Context()), req, "memories")
	c.Finalize(req)
	if !c.Inserted() {
		t.Fatal("Inserted() = false after Finalize inserted a content")
	}
	ctx := c.WithInserted(t.Context())
	if !IsInserted(ctx, req.Contents[0]) {
		t.Error("IsInserted(inserted content) = false")
	}
	if IsInserted(ctx, query) || IsInserted(ctx, nil) {
		t.Error("IsInserted reports a content Finalize did not insert")
	}
	if IsInserted(t.Context(), req.Contents[0]) {
		t.Error("IsInserted = true on a context without WithInserted")
	}
	var nilCollector *Collector
	if nilCollector.Inserted() {
		t.Error("nil Collector reports Inserted")
	}
}
