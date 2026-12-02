//! Render Step5 Preview with the checkpoint's Jinja template.

use std::collections::HashMap;

use dynamo_renderer::PromptFormatter;
use serde_json::{Value, json};

use super::pydantic_dump::{
    continues_final_message, engine_message, normalize_tools, parse_tool_arguments, pydantic_bool,
    split_continuation,
};
use super::template_context::PreservedRequest;
use crate::render::reasoning::{requested_effort, requested_thinking};

/// `apply_chat_template` arguments SGLang passes itself, which fail its call as
/// kwargs. A falsy `continue_final_message` or `return_assistant_tokens_mask` is
/// that argument's default and a server's default `chat_template` renders
/// another template; the engine renders those.
const FAILING_KWARGS: &[&str] = &[
    "add_generation_prompt",
    "conversation",
    "messages",
    "return_dict",
    "tokenize",
    "tools",
];

/// `apply_chat_template` flags that fail its call only when truthy.
const DEFAULT_FALSE_KWARGS: &[&str] = &["continue_final_message", "return_assistant_tokens_mask"];

/// Dynamo's own template context, which `chat_template_kwargs` cannot override
/// as they override `apply_chat_template`'s special tokens in Python.
const CONTEXT_TOKENS: &[&str] = &["bos_token", "eos_token", "unk_token"];

const EFFORT_TIERS: &[&str] = &[
    "none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max",
];

const MEDIA_PARTS: &[&str] = &[
    "image_url",
    "input_image",
    "video_url",
    "audio_url",
    "input_audio",
];

/// StepFun's templates (Step-3.5-Flash, Step-3.7-Flash, Step-5-Preview):
/// Qwen3-Coder's tool-call format, tool results in a `tool_response` turn, and
/// `<im_patch>` for images.
pub(crate) fn is_step5_template(template: &str) -> bool {
    [
        "<|im_start|>tool_response",
        "<im_patch>",
        "<function=",
        "<parameter=",
    ]
    .iter()
    .all(|text| template.contains(text))
}

/// Render an SGLang chat request body. Returns the prompt and the
/// `continue_final_message` prefix, which SGLang tokenizes separately.
pub(crate) fn render(
    formatter: &PromptFormatter,
    content_parts: Option<bool>,
    message_context: &str,
    mut request: Value,
    defaults: &HashMap<String, Value>,
) -> Result<(String, String), String> {
    let Some(Value::Array(messages)) = request.get_mut("messages").map(Value::take) else {
        return Err("messages must be an array".into());
    };
    // `_validate_request`.
    if messages.is_empty() {
        return Err("Messages cannot be empty.".into());
    }
    validate_tool_choice(&request, &messages)?;
    coerce_effort(&mut request)?;
    failing_kwargs(&request, defaults)?;
    let mut args = template_args(&request, defaults)?;
    if let Some(key) = CONTEXT_TOKENS.iter().find(|key| args.contains_key(**key)) {
        return Err(format!("chat_template_kwargs.{key}"));
    }
    let tools = template_tools(&request)?;
    let mut messages: Vec<Value> = messages.into_iter().map(engine_message).collect();
    for message in &mut messages {
        parse_tool_arguments(message)?;
    }
    let mut messages = messages
        .into_iter()
        .map(|message| template_message(message, content_parts))
        .collect::<Result<Vec<_>, _>>()?;
    let prefix = split_continuation(&mut messages, continues_final_message(&request)?);
    // `apply_chat_template` fails on an empty conversation.
    if messages.is_empty() {
        return Err("no messages to render".into());
    }
    if messages
        .iter()
        .chain(tools.iter().flatten())
        .any(has_negative_zero)
    {
        return Err("negative zero requires engine rendering".into());
    }
    let PromptFormatter::OAI(formatter) = formatter;
    args.insert(message_context.into(), Value::Array(messages));
    let prompt = formatter
        .render(&PreservedRequest { tools, args })
        .map_err(|error| format!("{error:#}"))?;
    Ok((prompt, prefix))
}

/// `_validate_request`'s `tool_choice` checks, over the request's tools and the
/// tools `root`, `system` and `developer` messages carry (`_effective_tools`).
fn validate_tool_choice(request: &Value, messages: &[Value]) -> Result<(), String> {
    let message_tools: Vec<&Value> = messages
        .iter()
        .filter(|message| {
            let role = message["role"].as_str().unwrap_or_default().to_lowercase();
            ["root", "system", "developer"].contains(&role.as_str())
        })
        .filter_map(|message| message["tools"].as_array())
        .flatten()
        .collect();
    let tools: Vec<&Value> = request["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .chain(message_tools.iter().copied())
        .collect();
    let name = |tool: &Value| tool["function"]["name"].clone();
    match &request["tool_choice"] {
        Value::String(choice) if choice.eq_ignore_ascii_case("required") && tools.is_empty() => {
            return Err("Tools cannot be empty if tool choice is set to required.".into());
        }
        Value::Null | Value::String(_) => {}
        choice => {
            if tools.is_empty() {
                return Err(
                    "Tools cannot be empty if tool choice is set to a specific tool.".into(),
                );
            }
            let wanted = &choice["function"]["name"];
            if !tools.iter().any(|tool| name(tool) == *wanted) {
                let wanted = wanted.as_str().unwrap_or_default();
                return Err(format!("Tool '{wanted}' not found in tools list."));
            }
        }
    }
    if message_tools.is_empty() {
        return Ok(());
    }
    let names: Vec<Value> = tools.iter().map(|tool| name(tool)).collect();
    if (1..names.len()).any(|i| names[..i].contains(&names[i])) {
        return Err("Tool names must be unique across request and message tools.".into());
    }
    Ok(())
}

/// The request's kwargs over the server's defaults that `apply_chat_template`
/// rejects, a 400 in Python rather than a different render; `_validate_request`
/// rejects the request's own `chat_template` unless the server trusts it.
fn failing_kwargs(request: &Value, defaults: &HashMap<String, Value>) -> Result<(), String> {
    let own = request["chat_template_kwargs"].as_object();
    if own.is_some_and(|kwargs| kwargs.contains_key("chat_template")) {
        return Err("Request-supplied chat_template is not allowed.".into());
    }
    let kwarg = |key: &&str| {
        own.and_then(|kwargs| kwargs.get(*key))
            .or_else(|| defaults.get(*key))
    };
    let failing = FAILING_KWARGS.iter().find(|key| kwarg(key).is_some());
    let truthy = DEFAULT_FALSE_KWARGS.iter().find(|key| {
        kwarg(key).is_some_and(|value| minijinja::Value::from_serialize(value).is_true())
    });
    match failing.or(truthy) {
        Some(key) => Err(format!("chat_template_kwargs.{key}")),
        None => Ok(()),
    }
}

/// pydantic's `ReasoningEffortType` on the request's own effort (`reasoning`'s
/// first, as `normalize_reasoning_inputs` reads it): a tier, or a float in
/// [0, 0.99], numeric strings included. The float reaches the template, which
/// cannot print it unless a kwargs effort replaces it.
fn coerce_effort(request: &mut Value) -> Result<(), String> {
    let Some(effort) = requested_effort(request).cloned() else {
        return Ok(());
    };
    let float = match &effort {
        Value::String(tier) if EFFORT_TIERS.contains(&tier.as_str()) => return Ok(()),
        Value::String(text) => text.trim().parse::<f64>().ok(),
        Value::Number(number) => number.as_f64(),
        _ => None,
    }
    .filter(|f| (0.0..=0.99).contains(f))
    .ok_or_else(|| format!("invalid reasoning effort: {effort}"))?;
    if let Some(reasoning) = request.get_mut("reasoning").and_then(Value::as_object_mut) {
        reasoning.remove("effort");
        reasoning.remove("reasoning_effort");
    }
    request["reasoning_effort"] = float.into();
    Ok(())
}

/// The message SGLang's Jinja path hands the template: content as
/// `process_content_for_template_format` (the template's content format) and
/// `normalize_tool_content` leave it.
fn template_message(mut message: Value, content_parts: Option<bool>) -> Result<Value, String> {
    if let Some(fields) = message.as_object_mut() {
        // StepFun's templates read only the request's tools.
        fields.remove("tools");
    }
    let Some(parts) = message["content"].as_array() else {
        return Ok(message);
    };
    let content_parts =
        content_parts.ok_or_else(|| "cannot determine the template's content format".to_owned())?;
    let mut kept = Vec::new();
    for part in parts {
        match part["type"].as_str() {
            Some("text" | "input_text") => kept.push(json!({"type": "text", "text": part["text"]})),
            Some(kind) if MEDIA_PARTS.contains(&kind) => {
                return Err("Step5 media requires engine rendering".into());
            }
            // The template skips every part but text and images.
            Some("tool_reference") if content_parts => {
                kept.push(json!({"type": "tool_reference", "name": part["name"]}));
            }
            _ => {}
        }
    }
    let all_text = kept.iter().all(|part| part["type"] == "text");
    message["content"] = if !content_parts || (message["role"] == "tool" && all_text) {
        let texts: Vec<_> = kept
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect();
        texts.join(" ").into()
    } else {
        kept.into()
    };
    Ok(message)
}

fn template_args(
    request: &Value,
    defaults: &HashMap<String, Value>,
) -> Result<HashMap<String, Value>, String> {
    let mut kwargs: HashMap<String, Value> = match &request["chat_template_kwargs"] {
        Value::Null => HashMap::new(),
        Value::Object(kwargs) => kwargs.clone().into_iter().collect(),
        _ => return Err("chat_template_kwargs must be an object".into()),
    };
    // `normalize_reasoning_inputs`.
    if let Some(thinking) = requested_thinking(request) {
        kwargs.entry("thinking".into()).or_insert(thinking.into());
        kwargs
            .entry("enable_thinking".into())
            .or_insert(thinking.into());
    }
    // `_convert_to_internal_request`: the kwargs effort replaces the request's.
    let effort = kwargs
        .remove("reasoning_effort")
        .filter(|effort| !effort.is_null())
        .or_else(|| requested_effort(request).cloned());
    // `_process_messages`: the defaults fill in the kwargs, and a default effort
    // stands in for a missing one.
    for (key, value) in defaults {
        kwargs.entry(key.clone()).or_insert_with(|| value.clone());
    }
    // `render_jinja_template` raises unless `documents` iterates as dicts.
    if !valid_documents(kwargs.get("documents").unwrap_or(&Value::Null)) {
        return Err("chat_template_kwargs.documents must iterate as objects".into());
    }
    let effort = effort.or_else(|| {
        kwargs
            .get("reasoning_effort")
            .filter(|effort| !effort.is_null())
            .cloned()
    });
    // `_apply_jinja_template`: the kwargs override the effort, a default one included.
    let mut args: HashMap<String, Value> = effort
        .map(|effort| ("reasoning_effort".to_owned(), effort))
        .into_iter()
        .collect();
    args.extend(kwargs);
    Ok(args)
}

/// `_process_messages`: the request tools as `Tool.model_dump()` gives them; only
/// the named tool for a named `tool_choice`, and none for `"none"`.
fn template_tools(request: &Value) -> Result<Option<Vec<Value>>, String> {
    let choice = &request["tool_choice"];
    let Some(tools) = request["tools"]
        .as_array()
        .filter(|tools| !tools.is_empty())
    else {
        return Ok(None);
    };
    if choice == "none" {
        return Ok(None);
    }
    let mut tools = normalize_tools(tools)?
        .into_iter()
        .zip(tools)
        .map(|(mut dump, tool)| {
            // `Tool._serialize` drops an unset `defer_loading`, null included.
            if let Some(defer) = tool.get("defer_loading").filter(|v| !v.is_null()) {
                dump["defer_loading"] = pydantic_bool(defer)?.into();
            }
            // `Tool.type` is any string, dumped as sent.
            if let Some(kind) = tool.get("type").filter(|kind| kind.is_string()) {
                dump["type"] = kind.clone();
            }
            Ok(dump)
        })
        .collect::<Result<Vec<_>, String>>()?;
    if choice.is_object() {
        tools.retain(|tool| tool["function"]["name"] == choice["function"]["name"]);
    }
    Ok((!tools.is_empty()).then_some(tools))
}

/// `render_jinja_template`: Python iterates `documents` and requires each item
/// to be a dict, so only an empty string or object passes besides a list of objects.
fn valid_documents(documents: &Value) -> bool {
    match documents {
        Value::Null => true,
        Value::Array(items) => items.iter().all(Value::is_object),
        Value::String(text) => text.is_empty(),
        Value::Object(fields) => fields.is_empty(),
        Value::Bool(_) | Value::Number(_) => false,
    }
}

/// Whether `value` holds a negative zero: serde_json reads JSON `-0` as `-0.0`,
/// where the engine's orjson reads the integer `0`.
fn has_negative_zero(value: &Value) -> bool {
    match value {
        Value::Number(number) => number
            .as_f64()
            .is_some_and(|f| f == 0.0 && f.is_sign_negative()),
        Value::Array(items) => items.iter().any(has_negative_zero),
        Value::Object(fields) => fields.values().any(has_negative_zero),
        _ => false,
    }
}
