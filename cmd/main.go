package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/responses"

	"github.com/joho/godotenv"
	"google.golang.org/genai"
)

type commandOption struct {
	Command     string `json:"command"`
	Explanation string `json:"explanation"`
	SafetyNote  string `json:"safety_note,omitempty"`
}

type commandResponse struct {
	Commands []commandOption `json:"commands"`
}

type provider string

const (
	providerGemini provider = "gemini"
	providerOpenAI provider = "openai"
)

var commandResponseSchema = map[string]any{
	"type": "object",
	"properties": map[string]any{
		"commands": map[string]any{
			"type":     "array",
			"minItems": 1,
			"maxItems": 5,
			"items": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"command": map[string]any{
						"type": "string",
					},
					"explanation": map[string]any{
						"type": "string",
					},
					"safety_note": map[string]any{
						"type": []any{"string", "null"},
					},
				},
				"required":             []string{"command", "explanation", "safety_notes"},
				"additionalProperties": false,
			},
		},
	},
	"required":             []string{"commands"},
	"additionalProperties": false,
}

func main() {
	// load env
	err := godotenv.Load()
	if err != nil {
		log.Println(".env file not found")
	}
	// Enforce the exact usage: ss "query example"
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "Usage: ss \"your request\"")
		os.Exit(2)
	}

	query := strings.TrimSpace(os.Args[1])
	if query == "" {
		fmt.Fprintln(os.Stderr, "Error: empty request.")
		os.Exit(2)
	}

	// Create a cancellable context for the provider call.
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()

	commands, err := generateCommands(ctx, query)
	if err != nil {
		fmt.Fprintln(os.Stderr, "Error:", err)
		os.Exit(1)
	}

	if len(commands.Commands) == 0 {
		fmt.Fprintln(os.Stderr, "No commands returned.")
		os.Exit(1)
	}

	fmt.Println("Proposed commands:")
	for i, cmd := range commands.Commands {
		fmt.Printf("%d) %s\n", i+1, cmd.Command)
		fmt.Printf("   %s\n", cmd.Explanation)
		if cmd.SafetyNote != "" {
			fmt.Printf("Safety: %s\n", cmd.SafetyNote)
		}
	}

	choice, err := promptChoice(len(commands.Commands))
	if err != nil {
		fmt.Fprintln(os.Stderr, "Error:", err)
		os.Exit(1)
	}
	if choice == 0 {
		fmt.Println("Cancelled.")
		return
	}

	selected := commands.Commands[choice-1].Command
	if err := runCommand(selected); err != nil {
		fmt.Fprintln(os.Stderr, "Command failed:", err)
		os.Exit(1)
	}
}

// generateCommands calls the configured provider and returns a structured list of shell commands.
func generateCommands(ctx context.Context, query string) (commandResponse, error) {
	provider, err := parseProvider(os.Getenv("SHELLSENSEI_PROVIDER"))
	if err != nil {
		return commandResponse{}, err
	}

	switch provider {
	case providerGemini:
		return generateCommandsGemini(ctx, query)
	case providerOpenAI:
		return generateCommandsOpenAI(ctx, query)
	default:
		return commandResponse{}, fmt.Errorf("unsupported provider: %s", provider)
	}
}

func generateCommandsOpenAI(ctx context.Context, query string) (commandResponse, error) {
	apiKey, ok := os.LookupEnv("OPENAI_API_KEY")
	if !ok || strings.TrimSpace(apiKey) == "" {
		return commandResponse{}, errors.New("OPENAI_API_KEY is not set")
	}

	model := strings.TrimSpace(os.Getenv("SHELLSENSEI_MODEL"))
	if model == "" {
		model = string(openai.ChatModelGPT5_2)
	}

	client := openai.NewClient(option.WithAPIKey(apiKey))

	prompt := strings.TrimSpace(fmt.Sprintf(`You are ShellSensei, an expert Unix shell assistant.
Given a user request, propose 1-3 safe, minimal shell commands that accomplish the task.
Use POSIX-compatible commands where possible. Prefer idempotent or careful operations.
If a command could be destructive, add a safety note - the safety note should be a string.
Return only JSON that matches the provided schema. No extra text.

User request: %q`, query))

	resp, err := client.Responses.New(ctx, responses.ResponseNewParams{
		Model: openai.ChatModel(model),
		Input: responses.ResponseNewParamsInputUnion{
			OfString: openai.String(prompt),
		},
		Text: responses.ResponseTextConfigParam{
			Format: responses.ResponseFormatTextConfigParamOfJSONSchema(
				"shell_commands",
				commandResponseSchema,
			),
		},
	})
	if err != nil {
		return commandResponse{}, err
	}

	var out commandResponse
	if err := json.Unmarshal([]byte(resp.OutputText()), &out); err != nil {
		return commandResponse{}, fmt.Errorf("parse response: %w", err)
	}

	if len(out.Commands) == 0 {
		return commandResponse{}, errors.New("model returned zero commands")
	}
	return out, nil
}

func generateCommandsGemini(ctx context.Context, query string) (commandResponse, error) {
	apiKey := strings.TrimSpace(os.Getenv("GEMINI_API_KEY"))
	if apiKey == "" {
		apiKey = strings.TrimSpace(os.Getenv("GOOGLE_API_KEY"))
	}
	if apiKey == "" {
		return commandResponse{}, errors.New("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set")
	}

	model := strings.TrimSpace(os.Getenv("SHELLSENSEI_MODEL"))
	if model == "" {
		model = "gemini-2.5-flash"
	}

	client, err := genai.NewClient(ctx, &genai.ClientConfig{
		APIKey:  apiKey,
		Backend: genai.BackendGeminiAPI,
	})
	if err != nil {
		return commandResponse{}, err
	}

	prompt := strings.TrimSpace(fmt.Sprintf(`You are ShellSensei, an expert Unix shell assistant.
Given a user request, propose 1-3 safe, minimal shell commands that accomplish the task.
Use POSIX-compatible commands where possible. Prefer idempotent or careful operations.
If a command could be destructive, add a safety note - the safety note should be a string.
Return only JSON that matches the provided schema. No extra text.

User request: %q`, query))

	resp, err := client.Models.GenerateContent(
		ctx,
		model,
		genai.Text(prompt),
		nil,
	)
	if err != nil {
		return commandResponse{}, err
	}

	text := strings.TrimSpace(resp.Text())
	if text == "" {
		return commandResponse{}, errors.New("gemini returned empty text")
	}
	text = strings.TrimSpace(text)
	text = strings.TrimPrefix(text, "```json")
	text = strings.TrimSuffix(text, "```")
	text = strings.TrimSpace(text)
	fmt.Println(text)
	var out commandResponse
	if err := json.Unmarshal([]byte(text), &out); err != nil {
		return commandResponse{}, fmt.Errorf("parse response: %w", err)
	}
	if len(out.Commands) == 0 {
		return commandResponse{}, errors.New("model returned zero commands")
	}
	return out, nil
}

func parseProvider(raw string) (provider, error) {
	raw = strings.TrimSpace(strings.ToLower(raw))
	if raw == "" {
		return providerGemini, nil
	}
	switch raw {
	case string(providerGemini):
		return providerGemini, nil
	case string(providerOpenAI):
		return providerOpenAI, nil
	default:
		return "", fmt.Errorf("unsupported provider: %s", raw)
	}
}

func promptChoice(max int) (int, error) {
	reader := bufio.NewReader(os.Stdin)
	for {
		fmt.Printf("Choose a command to run (1-%d) or 0 to cancel: ", max)
		line, err := reader.ReadString('\n')
		if err != nil {
			return 0, err
		}
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		val, err := strconv.Atoi(line)
		if err != nil || val < 0 || val > max {
			fmt.Println("Invalid selection.")
			continue
		}
		return val, nil
	}
}

func runCommand(command string) error {
	shell := strings.TrimSpace(os.Getenv("SHELL"))
	if shell == "" {
		shell = "sh"
	}

	cwd, err := os.Getwd()
	if err != nil {
		return err
	}

	cmd := exec.Command(shell, "-lc", command)
	cmd.Dir = cwd
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}
