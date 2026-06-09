package config

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestConfig_ModelConfigSanitizedCommand(t *testing.T) {
	config := &ModelConfig{
		Cmd: `python model1.py \
    --arg1 value1 \
    --arg2 value2`,
	}

	args, err := config.SanitizedCommand()
	assert.NoError(t, err)
	assert.Equal(t, []string{"python", "model1.py", "--arg1", "value1", "--arg2", "value2"}, args)
}

func TestConfig_ModelFilters(t *testing.T) {
	content := `
macros:
  default_strip: "temperature, top_p"
models:
  model1:
    cmd: path/to/cmd --port ${PORT}
    filters:
      # macros inserted and list is cleaned of duplicates and empty strings
      stripParams: "model, top_k, top_k, temperature, ${default_strip}, , ,"
  # check for strip_params (legacy field name) compatibility
  legacy:
    cmd: path/to/cmd --port ${PORT}
    filters:
      strip_params: "model, top_k, top_k, temperature, ${default_strip}, , ,"
`
	config, err := LoadConfigFromReader(strings.NewReader(content))
	assert.NoError(t, err)
	for modelId, modelConfig := range config.Models {
		t.Run(fmt.Sprintf("Testing macros in filters for model %s", modelId), func(t *testing.T) {
			assert.Equal(t, "model, top_k, top_k, temperature, temperature, top_p, , ,", modelConfig.Filters.StripParams)
			sanitized, err := modelConfig.Filters.SanitizedStripParams()
			if assert.NoError(t, err) {
				// model has been removed
				// empty strings have been removed
				// duplicates have been removed
				assert.Equal(t, []string{"temperature", "top_k", "top_p"}, sanitized)
			}
		})
	}
}

func TestConfig_ModelSendLoadingState(t *testing.T) {
	content := `
sendLoadingState: true
models:
  model1:
    cmd: path/to/cmd --port ${PORT}
    sendLoadingState: false
  model2:
    cmd: path/to/cmd --port ${PORT}
`
	config, err := LoadConfigFromReader(strings.NewReader(content))
	assert.NoError(t, err)
	assert.True(t, config.SendLoadingState)
	if assert.NotNil(t, config.Models["model1"].SendLoadingState) {
		assert.False(t, *config.Models["model1"].SendLoadingState)
	}
	if assert.NotNil(t, config.Models["model2"].SendLoadingState) {
		assert.True(t, *config.Models["model2"].SendLoadingState)
	}
}

func TestConfig_SetParamsByIDAutoAlias(t *testing.T) {
	content := `
models:
  model1:
    cmd: path/to/cmd --port ${PORT}
    filters:
      setParamsByID:
        "${MODEL_ID}:high":
          reasoning_effort: high
        "${MODEL_ID}:low":
          reasoning_effort: low
`
	cfg, err := LoadConfigFromReader(strings.NewReader(content))
	assert.NoError(t, err)

	// Keys (other than the model's own ID) should be registered as aliases
	realName, found := cfg.RealModelName("model1:high")
	assert.True(t, found, "model1:high should be an auto-registered alias")
	assert.Equal(t, "model1", realName)

	realName, found = cfg.RealModelName("model1:low")
	assert.True(t, found, "model1:low should be an auto-registered alias")
	assert.Equal(t, "model1", realName)

	// Auto-aliases should also appear in modelConfig.Aliases
	aliases := cfg.Models["model1"].Aliases
	assert.Contains(t, aliases, "model1:high")
	assert.Contains(t, aliases, "model1:low")
}

func TestConfig_SetParamsByIDAutoAliasConflictWithModelID(t *testing.T) {
	content := `
models:
  model1:
    cmd: path/to/cmd --port ${PORT}
    filters:
      setParamsByID:
        model2:
          reasoning_effort: high
  model2:
    cmd: path/to/cmd --port ${PORT}
`
	_, err := LoadConfigFromReader(strings.NewReader(content))
	assert.ErrorContains(t, err, "conflicts with an existing model ID")
}

func TestConfig_SetParamsByIDAutoAliasConflictWithOtherModel(t *testing.T) {
	content := `
models:
  model1:
    cmd: path/to/cmd --port ${PORT}
    filters:
      setParamsByID:
        "shared-alias":
          reasoning_effort: high
  model2:
    cmd: path/to/cmd --port ${PORT}
    filters:
      setParamsByID:
        "shared-alias":
          reasoning_effort: low
`
	_, err := LoadConfigFromReader(strings.NewReader(content))
	assert.ErrorContains(t, err, "duplicate alias")
}

func TestConfig_ModelFiltersWithSetParams(t *testing.T) {
	content := `
models:
  model1:
    cmd: path/to/cmd --port ${PORT}
    filters:
      stripParams: "top_k"
      setParams:
        temperature: 0.7
        top_p: 0.9
        stop:
          - "<|end|>"
          - "<|stop|>"
`
	config, err := LoadConfigFromReader(strings.NewReader(content))
	assert.NoError(t, err)

	modelConfig := config.Models["model1"]

	// Check stripParams
	stripParams, err := modelConfig.Filters.SanitizedStripParams()
	assert.NoError(t, err)
	assert.Equal(t, []string{"top_k"}, stripParams)

	// Check setParams
	setParams, keys := modelConfig.Filters.SanitizedSetParams()
	assert.NotNil(t, setParams)
	assert.Equal(t, []string{"stop", "temperature", "top_p"}, keys)
	assert.Equal(t, 0.7, setParams["temperature"])
	assert.Equal(t, 0.9, setParams["top_p"])
}

func TestConfig_MultimodalExplicit(t *testing.T) {
	t.Run("explicitly true", func(t *testing.T) {
		val := true
		mc := ModelConfig{Multimodal: &val}
		assert.True(t, mc.IsMultimodal("any-model"))
	})

	t.Run("explicitly false", func(t *testing.T) {
		val := false
		mc := ModelConfig{Multimodal: &val, Cmd: "llava-model"}
		assert.False(t, mc.IsMultimodal("llava"))
	})

	t.Run("nil uses heuristic", func(t *testing.T) {
		mc := ModelConfig{Cmd: "llama-server -m models/llava-v1.6.gguf"}
		assert.True(t, mc.IsMultimodal("my-model"))
	})

	t.Run("nil falls back to false for text models", func(t *testing.T) {
		mc := ModelConfig{Cmd: "llama-server -m models/llama-3-8b.gguf"}
		assert.False(t, mc.IsMultimodal("my-text-model"))
	})
}

func TestConfig_MultimodalHeuristic(t *testing.T) {
	tests := []struct {
		modelID string
		cmd     string
		name    string
		want    bool
	}{
		{"llava-v1.6", "llama-server -m llava.gguf", "", true},
		{"my-model", "llama-server -m llava-v1.6-mistral-7b.gguf", "", true},
		{"minicpm-v", "", "", true},
		{"gemma-3-4b", "", "", true},
		{"qwen2-vl-7b", "", "", true},
		{"pixtral-12b", "", "", true},
		{"internvl2-8b", "", "", true},
		{"cogvlm2", "", "", true},
		{"idefics2", "", "", true},
		{"phi-3-vision", "", "", true},
		{"phi-4-vision", "", "", true},
		{"llama-3-2-vision-11b", "", "", true},
		{"llama-4-scout-17b", "", "", true},
		{"mistral-small-vision", "", "", true},
		{"vlm-model", "", "", true},
		{"my-vl-model", "", "", true},
		// Text-only models should not match
		{"llama-3-8b", "", "", false},
		{"qwen-2.5-7b", "", "", false},
		{"mistral-7b", "", "", false},
		{"phi-3-mini", "", "", false},
		{"gemma-2-9b", "", "", false},
		{"deepseek-r1", "", "", false},
	}

	for _, tt := range tests {
		t.Run(tt.modelID, func(t *testing.T) {
			mc := ModelConfig{Cmd: tt.cmd, Name: tt.name}
			got := mc.IsMultimodal(tt.modelID)
			assert.Equal(t, tt.want, got)
		})
	}
}

func TestConfig_MultimodalYAML(t *testing.T) {
	content := strings.NewReader("models:\n  vision-model:\n    cmd: path/to/cmd --port ${PORT}\n    multimodal: true\n  text-model:\n    cmd: path/to/cmd --port ${PORT}\n    multimodal: false\n  auto-model:\n    cmd: path/to/cmd --port ${PORT}\n")
	cfg, err := LoadConfigFromReader(content)
	assert.NoError(t, err)

	if assert.NotNil(t, cfg.Models["vision-model"].Multimodal) {
		assert.True(t, *cfg.Models["vision-model"].Multimodal)
	}
	if assert.NotNil(t, cfg.Models["text-model"].Multimodal) {
		assert.False(t, *cfg.Models["text-model"].Multimodal)
	}
	assert.Nil(t, cfg.Models["auto-model"].Multimodal)
}
