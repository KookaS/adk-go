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
	"time"

	"github.com/anthropics/anthropic-sdk-go"

	"google.golang.org/adk/v2/model"
)

// oneHourTTLThreshold is the smallest [model.ContextCacheConfig.TTL] that
// selects the 1-hour cache. Claude offers only 5 minutes and 1 hour, and the
// 1-hour cache costs more to write, so only a TTL of at least an hour pays
// for it. It matches adk-python's _ONE_HOUR_TTL_SECONDS
// (models/_prompt_cache.py).
const oneHourTTLThreshold = time.Hour

// resolvePromptCache returns the prompt cache config that governs req, or nil
// for no caching. A config set on the client, [ClientConfig.PromptCache], wins
// and is used as is. Without one, a request that carries the runner's
// [model.ContextCacheConfig] in req.CacheConfig is cached too, with a 1-hour
// TTL when the config's TTL is at least an hour and 5 minutes otherwise.
//
// Claude has no cache resource to create, so the config's CacheIntervals and
// CreateHTTPOptions have no meaning here. MinTokens does: the request is left
// uncached when the previous request's prompt was known to be smaller. The
// first request of an agent has no previous count and is cached. This follows
// adk-python's resolve_cache_config (models/_prompt_cache.py).
func resolvePromptCache(client *PromptCacheConfig, req *model.LLMRequest) *PromptCacheConfig {
	if client != nil {
		return client
	}
	cfg := req.CacheConfig
	if cfg == nil {
		return nil
	}
	if req.PreviousPromptTokenCount > 0 && req.PreviousPromptTokenCount < cfg.MinTokens {
		return nil
	}
	if cfg.TTL >= oneHourTTLThreshold {
		return &PromptCacheConfig{TTL: PromptCacheTTL1h}
	}
	return &PromptCacheConfig{TTL: PromptCacheTTL5m}
}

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
// last tool definition, the system instruction block, and the last cacheable
// (non-thinking) block in messages, matching adk-python's _apply_cache_breakpoints.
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

	if len(system) > 0 {
		system[len(system)-1].CacheControl = cc
	}
	return system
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
