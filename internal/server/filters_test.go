package server

import (
	"bytes"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/tidwall/gjson"
)

func TestServer_ApplyFilters(t *testing.T) {
	t.Run("useModelName rewrite", func(t *testing.T) {
		out, err := applyFilters([]byte(`{"model":"alias","temp":1}`), "alias", "real-model", config.Filters{})
		if err != nil {
			t.Fatalf("applyFilters: %v", err)
		}
		if got := gjson.GetBytes(out, "model").String(); got != "real-model" {
			t.Errorf("model = %q, want real-model", got)
		}
	})

	t.Run("strip and set params", func(t *testing.T) {
		f := config.Filters{
			StripParams: "temperature",
			SetParams:   map[string]any{"top_p": 0.9},
		}
		out, err := applyFilters([]byte(`{"model":"m","temperature":0.7}`), "m", "", f)
		if err != nil {
			t.Fatalf("applyFilters: %v", err)
		}
		if gjson.GetBytes(out, "temperature").Exists() {
			t.Error("temperature should be stripped")
		}
		if got := gjson.GetBytes(out, "top_p").Float(); got != 0.9 {
			t.Errorf("top_p = %v, want 0.9", got)
		}
	})

	t.Run("setParamsByID overrides setParams", func(t *testing.T) {
		f := config.Filters{
			SetParams:     map[string]any{"top_p": 0.5},
			SetParamsByID: map[string]map[string]any{"alias": {"top_p": 0.1}},
		}
		out, err := applyFilters([]byte(`{"model":"alias"}`), "alias", "", f)
		if err != nil {
			t.Fatalf("applyFilters: %v", err)
		}
		if got := gjson.GetBytes(out, "top_p").Float(); got != 0.1 {
			t.Errorf("top_p = %v, want 0.1", got)
		}
	})
}

func TestServer_RewriteMultipartModel(t *testing.T) {
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	mw.WriteField("model", "old-name")
	mw.WriteField("language", "en")
	fw, _ := mw.CreateFormFile("file", "audio.wav")
	fw.Write([]byte("RIFFdata"))
	mw.Close()

	r := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &buf)
	r.Header.Set("Content-Type", mw.FormDataContentType())
	if err := r.ParseMultipartForm(32 << 20); err != nil {
		t.Fatalf("ParseMultipartForm: %v", err)
	}

	body, contentType, err := rewriteMultipartModel(r.MultipartForm, "new-name")
	if err != nil {
		t.Fatalf("rewriteMultipartModel: %v", err)
	}

	parsed, err := multipart.NewReader(bytes.NewReader(body), boundaryOf(t, contentType)).ReadForm(32 << 20)
	if err != nil {
		t.Fatalf("re-parse: %v", err)
	}
	if got := parsed.Value["model"][0]; got != "new-name" {
		t.Errorf("model = %q, want new-name", got)
	}
	if got := parsed.Value["language"][0]; got != "en" {
		t.Errorf("language = %q, want en", got)
	}
	fh := parsed.File["file"][0]
	f, _ := fh.Open()
	data, _ := io.ReadAll(f)
	f.Close()
	if string(data) != "RIFFdata" {
		t.Errorf("file data = %q, want RIFFdata", data)
	}
}

func boundaryOf(t *testing.T, contentType string) string {
	t.Helper()
	_, params, ok := strings.Cut(contentType, "boundary=")
	if !ok {
		t.Fatalf("no boundary in %q", contentType)
	}
	return params
}

func TestServer_FormFilterMiddleware(t *testing.T) {
	cfg := config.Config{Models: map[string]config.ModelConfig{
		"whisper": {UseModelName: "whisper-large-v3"},
	}}

	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	mw.WriteField("model", "whisper")
	fw, _ := mw.CreateFormFile("file", "a.wav")
	fw.Write([]byte("xx"))
	mw.Close()

	r := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &buf)
	r.Header.Set("Content-Type", mw.FormDataContentType())

	var gotModel string
	final := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = r.ParseMultipartForm(32 << 20)
		gotModel = r.MultipartForm.Value["model"][0]
	})
	CreateFormFilterMiddleware(cfg)(final).ServeHTTP(httptest.NewRecorder(), r)

	if gotModel != "whisper-large-v3" {
		t.Errorf("model rewritten to %q, want whisper-large-v3", gotModel)
	}
}

func TestServer_StripToolContext(t *testing.T) {
	t.Run("strips ctx from single tool", func(t *testing.T) {
		input := []byte(`{
			"model": "test",
			"tools": [{
				"function": {
					"name": "read_image",
					"parameters": {
						"properties": {
							"ctx": {"description": "context object", "type": "object"},
							"prompt": {"description": "the prompt", "type": "string"}
						}
					}
				}
			}]
		}`)
		out := stripToolContext(input)
		if gjson.GetBytes(out, "tools.0.function.parameters.properties.ctx").Exists() {
			t.Error("ctx should be stripped from tool")
		}
		if !gjson.GetBytes(out, "tools.0.function.parameters.properties.prompt").Exists() {
			t.Error("prompt should still be present")
		}
	})

	t.Run("strips ctx from multiple tools", func(t *testing.T) {
		input := []byte(`{
			"tools": [
				{"function": {"name": "tool1", "parameters": {"properties": {"ctx": {"type": "object"}, "a": {"type": "string"}}}}},
				{"function": {"name": "tool2", "parameters": {"properties": {"ctx": {"type": "object"}, "b": {"type": "string"}}}}}
			]
		}`)
		out := stripToolContext(input)
		if gjson.GetBytes(out, "tools.0.function.parameters.properties.ctx").Exists() {
			t.Error("ctx should be stripped from tool 0")
		}
		if gjson.GetBytes(out, "tools.1.function.parameters.properties.ctx").Exists() {
			t.Error("ctx should be stripped from tool 1")
		}
	})

	t.Run("no tools key returns unchanged", func(t *testing.T) {
		input := []byte(`{"model": "test", "messages": []}`)
		out := stripToolContext(input)
		if string(out) != string(input) {
			t.Error("body should be unchanged when no tools present")
		}
	})

	t.Run("tools without ctx returns unchanged", func(t *testing.T) {
		input := []byte(`{"tools": [{"function": {"name": "tool1", "parameters": {"properties": {"a": {"type": "string"}}}}}]}`)
		out := stripToolContext(input)
		if gjson.GetBytes(out, "tools.0.function.parameters.properties.a.type").String() != "string" {
			t.Error("other properties should remain intact")
		}
	})
}

func TestServer_StripImagesFromMessages(t *testing.T) {
	t.Run("strips image_url from array content", func(t *testing.T) {
		input := []byte(`{
			"messages": [{
				"role": "user",
				"content": [
					{"type": "image_url", "image_url": {"url": "data:image/png;base64,abc123"}},
					{"type": "text", "text": "Describe this"}
				]
			}]
		}`)
		out := stripImagesFromMessages(input)

		content := gjson.GetBytes(out, "messages.0.content")
		if !content.IsArray() {
			t.Fatal("content should still be an array")
		}
		count := 0
		content.ForEach(func(_, item gjson.Result) bool {
			if item.Get("type").String() == "image_url" {
				t.Error("image_url entry should have been stripped")
			}
			count++
			return true
		})
		if count != 1 {
			t.Errorf("expected 1 content entry, got %d", count)
		}
	})

	t.Run("leaves string content unchanged", func(t *testing.T) {
		input := []byte(`{"messages": [{"role": "user", "content": "Hello"}]}`)
		out := stripImagesFromMessages(input)
		if gjson.GetBytes(out, "messages.0.content").String() != "Hello" {
			t.Error("string content should be unchanged")
		}
	})

	t.Run("all-image content becomes empty string", func(t *testing.T) {
		input := []byte(`{
			"messages": [{
				"role": "user",
				"content": [
					{"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}
				]
			}]
		}`)
		out := stripImagesFromMessages(input)
		// When all content is images, we replace with empty string
		if gjson.GetBytes(out, "messages.0.content").String() != "" {
			t.Errorf("all-image content should become empty string, got: %s", gjson.GetBytes(out, "messages.0.content").Raw)
		}
	})

	t.Run("no messages returns unchanged", func(t *testing.T) {
		input := []byte(`{"model": "test"}`)
		out := stripImagesFromMessages(input)
		if string(out) != string(input) {
			t.Error("body should be unchanged when no messages")
		}
	})

	t.Run("multiple messages mixed content", func(t *testing.T) {
		input := []byte(`{
			"messages": [
				{"role": "user", "content": "plain text"},
				{"role": "assistant", "content": "response"},
				{"role": "user", "content": [
					{"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}},
					{"type": "text", "text": "What is this?"},
					{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,yyy"}}
				]}
			]
		}`)
		out := stripImagesFromMessages(input)

		// First two messages unchanged
		if gjson.GetBytes(out, "messages.0.content").String() != "plain text" {
			t.Error("first message should be unchanged")
		}
		if gjson.GetBytes(out, "messages.1.content").String() != "response" {
			t.Error("second message should be unchanged")
		}

		// Third message: only text entry remains
		content := gjson.GetBytes(out, "messages.2.content")
		count := 0
		content.ForEach(func(_, item gjson.Result) bool {
			count++
			if item.Get("type").String() == "image_url" {
				t.Error("image_url should have been stripped")
			}
			return true
		})
		if count != 1 {
			t.Errorf("expected 1 content entry in third message, got %d", count)
		}
	})
}
