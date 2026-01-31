# llm-bedrock-gpt-oss

[![PyPI](https://img.shields.io/pypi/v/llm-bedrock-gpt-oss.svg)](https://pypi.org/project/llm-bedrock-gpt-oss/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

Plugin for [LLM](https://llm.datasette.io/) adding support for GPT-OSS models on AWS Bedrock.

## Installation

Install this plugin in the same environment as LLM:

```bash
llm install llm-bedrock-gpt-oss
```

## Configuration

Configure AWS credentials using standard boto3 environment variables:

```bash
export AWS_DEFAULT_REGION=us-west-2
export AWS_PROFILE=personal
```

## Usage

Query the models:

```bash
llm -m bedrock-gpt-oss-120b "Ten great names for a pet robot"
```

```bash
llm -m bedrock-gpt-oss-20b "Write a haiku about coding"
```

## Options

- `max_tokens`, default 4096: Maximum number of tokens to generate

```bash
llm -m bedrock-gpt-oss-120b -o max_tokens 100 "Be brief: what is Python?"
```

## Models

| Alias | Model ID |
|-------|----------|
| `bedrock-gpt-oss-120b` | `openai.gpt-oss-120b-1:0` |
| `bedrock-gpt-oss-20b` | `openai.gpt-oss-20b-1:0` |
