package server

import (
	"bytes"
	"fmt"
	"io"
	"log/slog"
	"mime/multipart"
	"net/http"
	"os"
	"strconv"
	"strings"

	"github.com/mostlygeek/llama-swap/internal/chain"
	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/router"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

// CreateFilterMiddleware returns middleware that applies per-model request-body
// filters to JSON requests before they are forwarded upstream:
//
//   - UseModelName rewrite (issue #69)
//   - StripParams removal (issue #174)
//   - SetParams injection (issue #453)
//   - SetParamsByID per-alias overrides
//   - Tool context stripping (remove ctx from tool definitions)
//   - Image content stripping for non-multimodal models
//
// Non-JSON requests (GET, multipart forms) pass through untouched. The buffered
// body is re-attached with Content-Length / Transfer-Encoding cleanup so the
// downstream reverse proxy forwards the correct bytes (see issue #11).
func CreateFilterMiddleware(cfg config.Config) chain.Middleware {
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if !strings.Contains(r.Header.Get("Content-Type"), "application/json") {
				next.ServeHTTP(w, r)
				return
			}

			data, err := router.FetchContext(r, cfg)
			if err != nil {
				router.SendError(w, r, router.ErrNoModelInContext)
				return
			}

			useModelName, filters, ok := resolveFilters(cfg, data.Model)
			if !ok {
				next.ServeHTTP(w, r)
				return
			}

			body, err := io.ReadAll(r.Body)
			if err != nil {
				router.SendResponse(w, r, http.StatusBadRequest, "could not read request body")
				return
			}

			body, err = applyFilters(body, data.Model, useModelName, filters)
			if err != nil {
				router.SendResponse(w, r, http.StatusInternalServerError, err.Error())
				return
			}

			// Always strip ctx properties from tool definitions (llama.cpp compatibility).
			body = stripToolContext(body)

			// Strip image content for non-multimodal models.
			if modelCfg, found := cfg.Models[data.ModelID]; found && !modelCfg.IsMultimodal(data.ModelID) {
				body = stripImagesFromMessages(body)
			}

			// Debug dump: write the filtered request body to /tmp/llamaswap.txt
			// so you can inspect what llama-swap actually sends upstream.
			if slog.Default().Enabled(r.Context(), slog.LevelDebug) {
				if err := os.WriteFile("/tmp/llamaswap.txt", body, 0666); err != nil {
					slog.Warn("failed to write debug dump", "error", err)
				} else {
					slog.Debug("wrote filtered request body to /tmp/llamaswap.txt", "model", data.ModelID, "size", len(body))
				}
			}

			r.Body = io.NopCloser(bytes.NewReader(body))
			r.Header.Del("Transfer-Encoding")
			r.Header.Set("Content-Length", strconv.Itoa(len(body)))
			r.ContentLength = int64(len(body))

			next.ServeHTTP(w, r)
		})
	}
}

// CreateFormFilterMiddleware returns middleware that applies the UseModelName
// rewrite (issue #69) to multipart/form-data requests before they are forwarded
// upstream. JSON-body filters (StripParams, SetParams) do not apply to form
// endpoints; only the "model" field is rewritten.
//
// Non-multipart requests pass through untouched. When a rewrite is needed the
// form is reconstructed and re-attached with Content-Type / Content-Length
// cleanup so the downstream reverse proxy forwards the correct bytes.
func CreateFormFilterMiddleware(cfg config.Config) chain.Middleware {
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if !strings.Contains(r.Header.Get("Content-Type"), "multipart/form-data") {
				next.ServeHTTP(w, r)
				return
			}

			data, err := router.FetchContext(r, cfg)
			if err != nil {
				router.SendError(w, r, router.ErrNoModelInContext)
				return
			}

			useModelName, _, ok := resolveFilters(cfg, data.Model)
			if !ok || useModelName == "" {
				next.ServeHTTP(w, r)
				return
			}

			if err := r.ParseMultipartForm(32 << 20); err != nil {
				router.SendResponse(w, r, http.StatusBadRequest, fmt.Sprintf("error parsing multipart form: %s", err.Error()))
				return
			}

			body, contentType, err := rewriteMultipartModel(r.MultipartForm, useModelName)
			if err != nil {
				router.SendResponse(w, r, http.StatusInternalServerError, err.Error())
				return
			}

			r.Body = io.NopCloser(bytes.NewReader(body))
			r.MultipartForm = nil
			r.Header.Del("Transfer-Encoding")
			r.Header.Set("Content-Type", contentType)
			r.Header.Set("Content-Length", strconv.Itoa(len(body)))
			r.ContentLength = int64(len(body))

			next.ServeHTTP(w, r)
		})
	}
}

// rewriteMultipartModel reconstructs a multipart form, replacing the "model"
// field value with useModelName. It returns the encoded body and the matching
// Content-Type header (which carries the generated boundary).
func rewriteMultipartModel(form *multipart.Form, useModelName string) ([]byte, string, error) {
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)

	for key, values := range form.Value {
		for _, value := range values {
			if key == "model" {
				value = useModelName
			}
			field, err := mw.CreateFormField(key)
			if err != nil {
				return nil, "", fmt.Errorf("error recreating form field %s: %w", key, err)
			}
			if _, err := field.Write([]byte(value)); err != nil {
				return nil, "", fmt.Errorf("error writing form field %s: %w", key, err)
			}
		}
	}

	for key, headers := range form.File {
		for _, fh := range headers {
			part, err := mw.CreateFormFile(key, fh.Filename)
			if err != nil {
				return nil, "", fmt.Errorf("error recreating form file %s: %w", key, err)
			}
			file, err := fh.Open()
			if err != nil {
				return nil, "", fmt.Errorf("error opening uploaded file %s: %w", key, err)
			}
			if _, err := io.Copy(part, file); err != nil {
				file.Close()
				return nil, "", fmt.Errorf("error copying file data %s: %w", key, err)
			}
			file.Close()
		}
	}

	if err := mw.Close(); err != nil {
		return nil, "", fmt.Errorf("error finalizing multipart form: %w", err)
	}
	return buf.Bytes(), mw.FormDataContentType(), nil
}

// resolveFilters returns the filter settings for a requested model. UseModelName
// only applies to local models; peers carry filters but no name rewrite.
func resolveFilters(cfg config.Config, requested string) (useModelName string, filters config.Filters, ok bool) {
	if realName, found := cfg.RealModelName(requested); found {
		mc := cfg.Models[realName]
		return mc.UseModelName, mc.Filters.Filters, true
	}
	for _, peer := range cfg.Peers {
		for _, m := range peer.Models {
			if m == requested {
				return "", peer.Filters, true
			}
		}
	}
	return "", config.Filters{}, false
}

// applyFilters rewrites the JSON body in place. Order matches the legacy
// ProxyManager: useModelName, stripParams, setParams, then setParamsByID (which
// can override setParams).
func applyFilters(body []byte, requested, useModelName string, f config.Filters) ([]byte, error) {
	var err error

	if useModelName != "" {
		if body, err = sjson.SetBytes(body, "model", useModelName); err != nil {
			return nil, fmt.Errorf("error rewriting model name in JSON: %w", err)
		}
	}

	for _, param := range f.SanitizedStripParams() {
		if body, err = sjson.DeleteBytes(body, param); err != nil {
			return nil, fmt.Errorf("error stripping parameter %s from request", param)
		}
	}

	setParams, setKeys := f.SanitizedSetParams()
	for _, key := range setKeys {
		if body, err = sjson.SetBytes(body, key, setParams[key]); err != nil {
			return nil, fmt.Errorf("error setting parameter %s in request", key)
		}
	}

	byID, byIDKeys := f.SanitizedSetParamsByID(requested)
	for _, key := range byIDKeys {
		if body, err = sjson.SetBytes(body, key, byID[key]); err != nil {
			return nil, fmt.Errorf("error setting parameter %s in request", key)
		}
	}

	return body, nil
}

// stripToolContext removes the "ctx" property from each tool definition's
// parameters.properties in the JSON body. Some agentic frameworks inject large
// context objects as tools[*].function.parameters.properties.ctx which
// llama.cpp cannot handle. This is applied unconditionally because ctx is not
// part of the OpenAI tool schema and is never consumed by inference.
func stripToolContext(body []byte) []byte {
	toolsCount := gjson.GetBytes(body, "tools.#")
	if !toolsCount.Exists() || toolsCount.Int() == 0 {
		return body
	}

	stripped := 0
	for i := 0; i < int(toolsCount.Int()); i++ {
		path := fmt.Sprintf("tools.%d.function.parameters.properties.ctx", i)
		if gjson.GetBytes(body, path).Exists() {
			var err error
			body, err = sjson.DeleteBytes(body, path)
			if err != nil {
				// Log but don't fail — best-effort stripping.
				slog.Warn("stripToolContext: failed to delete", "path", path, "error", err)
				return body
			}
			stripped++
		}
	}

	if stripped > 0 {
		slog.Debug("stripToolContext: removed ctx from tool definitions", "count", stripped)
	}
	return body
}

// stripImagesFromMessages removes image_url content entries from message
// content arrays. When a model does not support multimodal input, tools like
// read_image inject base64-encoded image data that would pollute the context
// window. Only array-type content is affected; plain string content passes
// through unchanged.
func stripImagesFromMessages(body []byte) []byte {
	messagesCount := gjson.GetBytes(body, "messages.#")
	if !messagesCount.Exists() || messagesCount.Int() == 0 {
		return body
	}

	stripped := 0
	for i := 0; i < int(messagesCount.Int()); i++ {
		contentPath := fmt.Sprintf("messages.%d.content", i)
		content := gjson.GetBytes(body, contentPath)
		if !content.IsArray() {
			continue
		}

		var filtered []interface{}
		content.ForEach(func(_, item gjson.Result) bool {
			if item.Get("type").String() == "image_url" {
				stripped++
				return true // skip image entries
			}
			filtered = append(filtered, item.Value())
			return true
		})

		if stripped == 0 {
			continue
		}

		var err error
		if len(filtered) == 0 {
			// All content was images — replace with empty string to avoid empty array.
			body, err = sjson.SetBytes(body, contentPath, "")
		} else {
			body, err = sjson.SetBytes(body, contentPath, filtered)
		}
		if err != nil {
			slog.Warn("stripImagesFromMessages: failed to update content", "path", contentPath, "error", err)
			return body
		}
	}

	if stripped > 0 {
		slog.Debug("stripImagesFromMessages: removed image content entries", "count", stripped)
	}
	return body
}
