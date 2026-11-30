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

package llminternal

import (
	"encoding/json"
	"iter"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/dynamicinstruction"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

// dynamicTextTool adds per-turn text to every request it processes, the way
// load_artifacts adds the list of artifacts.
type dynamicTextTool struct{ text string }

func (d *dynamicTextTool) Name() string        { return "dynamic_text" }
func (d *dynamicTextTool) Description() string { return "" }
func (d *dynamicTextTool) IsLongRunning() bool { return false }
func (d *dynamicTextTool) ProcessRequest(ctx agent.Context, req *model.LLMRequest) error {
	dynamicinstruction.AppendInstruction(ctx, req, d.text)
	return nil
}

func TestPreprocessRoutesDynamicInstructions(t *testing.T) {
	const fromTool, fromToolset = "TOOL TEXT", "TOOLSET TEXT"
	llmAgent := &mockLLMAgent{s: &State{Toolsets: []tool.Toolset{&mockRequestProcessorToolset{
		name: "toolset",
		process: func(ctx agent.Context, req *model.LLMRequest) error {
			dynamicinstruction.AppendContext(ctx, req, fromToolset)
			return nil
		},
	}}}}
	for _, route := range []bool{false, true} {
		ctx := t.Context()
		if route {
			ctx = dynamicinstruction.WithRouting(ctx)
		}
		ictx := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{Agent: llmAgent})
		f := &Flow{Tools: []tool.Tool{&dynamicTextTool{text: fromTool}}}
		req := &model.LLMRequest{Contents: []*genai.Content{genai.NewContentFromText("q", genai.RoleUser)}}
		for _, err := range f.preprocess(ictx, req) {
			if err != nil {
				t.Fatalf("preprocess() error = %v", err)
			}
		}

		var si string
		if req.Config != nil && req.Config.SystemInstruction != nil {
			si = req.Config.SystemInstruction.Parts[0].Text
		}
		var got []string
		for _, c := range req.Contents {
			got = append(got, c.Parts[0].Text)
		}
		if !route {
			if want := fromTool + "\n\n" + fromToolset; si != want {
				t.Errorf("routing off: system instruction = %q, want %q", si, want)
			}
			if len(got) != 1 {
				t.Errorf("routing off: contents = %q, want only the user turn", got)
			}
			continue
		}
		if si != "" {
			t.Errorf("routing on: system instruction = %q, want none", si)
		}
		if len(got) != 3 || !strings.Contains(got[0], fromTool) || got[1] != fromToolset || got[2] != "q" {
			t.Errorf("routing on: contents = %q, want [labeled %q, %q, %q]", got, fromTool, fromToolset, "q")
		}
	}
}

// TestRunLiveKeepsDynamicInstructionsInSystemInstruction checks that live
// runs ignore routing: a live session sends the system instruction once per
// connection and history is not resent on resumption.
func TestRunLiveKeepsDynamicInstructionsInSystemInstruction(t *testing.T) {
	const text = "TOOL TEXT"
	setups := make(chan []byte, 1)
	client, _, _ := startLiveServerWithSetup(t, func(_ int, frame []byte) { setups <- frame }, func(_ int, conn *websocket.Conn) {
		blockUntilClientCloses(conn)
	})
	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		Tools:             []tool.Tool{&dynamicTextTool{text: text}},
	}
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	ctx = ctx.WithContext(dynamicinstruction.WithRouting(ctx))

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	go func() {
		for range seq { //nolint:errcheck // the setup frame carries the outcome
		}
	}()
	defer func() { _ = sess.Close() }()

	select {
	case frame := <-setups:
		var msg struct {
			Setup struct {
				SystemInstruction *genai.Content `json:"systemInstruction"`
			} `json:"setup"`
		}
		if err := json.Unmarshal(frame, &msg); err != nil {
			t.Fatalf("decoding setup frame: %v", err)
		}
		si := msg.Setup.SystemInstruction
		if si == nil || len(si.Parts) == 0 || si.Parts[0].Text != text {
			t.Errorf("setup system instruction = %+v, want the tool text %q", si, text)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the connection never sent its setup frame")
	}
}
