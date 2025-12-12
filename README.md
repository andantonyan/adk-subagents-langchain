# ADK Sub-Agent Pattern with LangChain

This repository implements the Google Agent Development Kit (ADK) hierarchical sub-agent pattern using LangChain v1 and LangGraph.

It demonstrates a "Root Agent" (Orchestrator) that delegates tasks to specialized "Sub-Agents" (e.g., NL2SQL, Visualization) using a shared state graph and custom middleware for explicit handoffs.

## Features

*   **Hierarchical Architecture**: A Root agent manages delegation to specialized sub-agents.
*   **Shared State**: Conversation history is preserved and shared across all agents in the workflow.
*   **Custom Middleware**: Uses LangChain middleware to dynamically inject routing instructions and intercept `transfer_to_agent` tool calls.
*   **LangGraph Integration**: Manages the control flow and state transitions between agents.

## Prerequisites

*   Node.js (v18 or higher)
*   A Google Gemini API Key (or other compatible LLM provider)
*   LangSmith API Key (optional, for tracing)

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/andantonyan/adk-subagents-langchain.git
    cd adk-subagents-langchain
    ```

2.  Install dependencies:
    ```bash
    npm install
    ```

## Configuration

1.  Copy the sample environment file:
    ```bash
    cp .env.sample .env
    ```

2.  Edit `.env` and add your API keys:

    ```env
    GOOGLE_API_KEY=your_google_api_key_here
    LANGCHAIN_TRACING_V2=true
    LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
    LANGCHAIN_PROJECT=adk-subagents-langchain
    LANGCHAIN_API_KEY=your_langchain_api_key_here
    ```

## Usage

Run the agent workflow using tsx:

```bash
npm start
```

## Architecture

The project uses `createAgentWorkflow` to compile a LangGraph `StateGraph`.

1.  **Root Agent**: Receives the initial user query.
2.  **Routing Logic**: Middleware injects descriptions of available sub-agents into the active agent's system prompt.
3.  **Handoffs**: When an agent calls the `transfer_to_agent` tool, the middleware intercepts the call, updates the graph state, and routes execution to the target agent.
4.  **Sub-Agents**: Perform specific tasks (SQL generation, Visualization) and transfer control back to the Root agent or other siblings as needed.