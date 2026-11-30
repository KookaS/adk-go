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

// applyCacheBreakpoints attaches ephemeral cache_control breakpoints to the
// last tool definition, the system instruction block, the last cacheable
// (non-thinking) block in messages, and the last cacheable block before the
// most recent assistant message. That makes four, Claude's per-request limit.
//
// The first three match adk-python's _apply_cache_breakpoints. Claude finds a
// previously written prefix by looking back about 20 blocks from each
// breakpoint, so when one step adds more blocks than that (a model turn
// calling twelve tools adds twelve tool_use and twelve tool_result blocks),
// the moving end-of-conversation breakpoint alone misses the prefix the
// previous request wrote. The fourth breakpoint sits at the end of the
// conversation before the last model turn, which is where the previous
// request put its conversation breakpoint when that request was this model's
// call, so that prefix is read however many blocks the model turn and its
// tool results added.
// adk-python accepts the miss instead and uses only three breakpoints.
func applyCacheBreakpoints(
	cacheCfg *PromptCacheConfig,
	system []anthropic.TextBlockParam,
	messages []anthropic.MessageParam,
	tools []anthropic.ToolUnionParam,
) []anthropic.TextBlockParam {
	if cacheCfg == nil {
		return system
	}
	cc := toCacheControlParam(cacheCfg)

	if len(tools) > 0 && tools[len(tools)-1].OfTool != nil {
		tools[len(tools)-1].OfTool.CacheControl = cc
	}

	markLastCacheableMessageBlock(messages, cc)
	if i := lastAssistantMessageIndex(messages); i > 0 {
		markLastCacheableMessageBlock(messages[:i], cc)
	}

	if len(system) > 0 {
		system[len(system)-1].CacheControl = cc
	}
	return system
}

// lastAssistantMessageIndex returns the index of the last assistant message
// in messages, or -1 when there is none.
func lastAssistantMessageIndex(messages []anthropic.MessageParam) int {
	for i, message := range slices.Backward(messages) {
		if message.Role == anthropic.MessageParamRoleAssistant {
			return i
		}
	}
	return -1
}

func markLastCacheableMessageBlock(messages []anthropic.MessageParam, cc anthropic.CacheControlEphemeralParam) {
	for _, message := range slices.Backward(messages) {
		blocks := message.Content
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
