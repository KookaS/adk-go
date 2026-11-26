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

// Package transcriptfit lets sliding-window compaction recognize the built-in
// summarizer refusing a transcript as too large, so that a refused roll-up can
// be retried with the window alone, and exists for that only.
//
// session/compaction builds the refusal with [Errorf], which wraps
// [ErrTooLarge], and internal/compactioninternal tests for it with errors.Is.
// Neither package can declare the sentinel for the other without exporting it
// from session/compaction, since compactioninternal imports that package.
// Because this package is internal, only code in this module can reach it.
package transcriptfit

import (
	"errors"
	"fmt"
)

// ErrTooLarge is wrapped into every error LLMSummarizer returns for a rendered
// transcript over its MaxTranscriptChars.
var ErrTooLarge = errors.New("transcript over the size limit")

// Errorf formats an error that wraps [ErrTooLarge] without adding its text.
//
// LLMSummarizer's refusal text has been released, and callers outside this
// module can match only on that text, so the sentinel must not change it.
func Errorf(format string, args ...any) error {
	return &tooLargeError{msg: fmt.Sprintf(format, args...)}
}

type tooLargeError struct{ msg string }

func (e *tooLargeError) Error() string { return e.msg }

func (e *tooLargeError) Unwrap() error { return ErrTooLarge }
