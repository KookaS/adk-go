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

package anthropicmodel

import (
	"slices"

	"github.com/anthropics/anthropic-sdk-go"
)

func toCacheControlParam(cfg *PromptCacheConfig) anthropic.CacheControlEphemeralParam {
	cc := anthropic.NewCacheControlEphemeralParam()
	if cfg != nil && cfg.TTL == PromptCacheTTL1h {
		cc.TTL = anthropic.CacheControlEphemeralTTLTTL1h
	} else {
		cc.TTL = anthropic.CacheControlEphemeralTTLTTL5m
	}
	return cc
}

// blockPos is the position of a content block within a message list: block
// index block of message index message.
type blockPos struct {
	message, block int
}

// applyCacheBreakpoints attaches ephemeral cache_control breakpoints to the
// last tool definition, the system instruction block, and the last cacheable
// (non-thinking) block in messages before end, matching adk-python's
// _apply_cache_breakpoints. Blocks from end on are request-only and change
// every turn, so a breakpoint after them would cache a prefix the next request
// never repeats; adk-python stops at the first transient message the same way
// (anthropic_llm.py, cache_end).
func applyCacheBreakpoints(
	cacheCfg *PromptCacheConfig,
	system []anthropic.TextBlockParam,
	messages []anthropic.MessageParam,
	tools []anthropic.ToolUnionParam,
	end blockPos,
) []anthropic.TextBlockParam {
	if cacheCfg == nil {
		return system
	}
	cc := toCacheControlParam(cacheCfg)

	if len(tools) > 0 && tools[len(tools)-1].OfTool != nil {
		tools[len(tools)-1].OfTool.CacheControl = cc
	}

	markLastCacheableMessageBlock(messages, cc, end)

	if len(system) > 0 {
		system[len(system)-1].CacheControl = cc
	}
	return system
}

func markLastCacheableMessageBlock(messages []anthropic.MessageParam, cc anthropic.CacheControlEphemeralParam, end blockPos) {
	for i, message := range slices.Backward(messages[:min(end.message+1, len(messages))]) {
		blocks := message.Content
		if i == end.message {
			blocks = blocks[:min(end.block, len(blocks))]
		}
		for j := len(blocks) - 1; j >= 0; j-- {
			block := &blocks[j]
			// Claude rejects cache_control on thinking and redacted_thinking blocks.
			if block.OfThinking != nil || block.OfRedactedThinking != nil {
				continue
			}
			if setBlockCacheControl(block, cc) {
				return
			}
		}
	}
}

func setBlockCacheControl(block *anthropic.ContentBlockParamUnion, cc anthropic.CacheControlEphemeralParam) bool {
	switch {
	case block.OfText != nil:
		block.OfText.CacheControl = cc
		return true
	case block.OfImage != nil:
		block.OfImage.CacheControl = cc
		return true
	case block.OfDocument != nil:
		block.OfDocument.CacheControl = cc
		return true
	case block.OfToolUse != nil:
		block.OfToolUse.CacheControl = cc
		return true
	case block.OfToolResult != nil:
		block.OfToolResult.CacheControl = cc
		return true
	default:
		return false
	}
}
