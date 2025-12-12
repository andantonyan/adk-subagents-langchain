import { BaseMessage, SystemMessage, ToolMessage } from '@langchain/core/messages';
import { tool } from '@langchain/core/tools';
import { Command, END, MessagesZodMeta, START, StateGraph } from '@langchain/langgraph';
import { BaseCheckpointSaver, BaseStore } from '@langchain/langgraph-checkpoint';
import { registry } from '@langchain/langgraph/zod';
import { type AgentMiddleware, createAgent, createMiddleware, type ReactAgent } from 'langchain';
import { z } from 'zod/v4';

export interface CreateAgentWorkflowConfig {
  agents: ReactAgent[];
  root?: string;
  checkpointer?: BaseCheckpointSaver;
  store?: BaseStore;
}

export const WorkflowState = z.object({
  messages: z.array(z.custom<BaseMessage>()).register(registry, MessagesZodMeta),
  active_agent: z.string().default('root_agent'),
});

export function createAgentWorkflow(config: CreateAgentWorkflowConfig) {
  const {agents, root, checkpointer, store} = config;

  if (!agents || agents.length === 0) {
    throw new Error('At least one agent is required to create a workflow.');
  }

  const agentNames: string[] = [];

  agents.forEach((agent, index) => {
    const name = agent.options.name;

    if (!name) {
      throw new Error(`Agent at index ${index} is missing a name.`);
    }

    if (agentNames.includes(name)) {
      throw new Error(`Duplicate agent name detected: "${name}".`);
    }
    agentNames.push(name);

    if (agent.options.checkpointer) {
      throw new Error(
        `Agent "${name}" has a checkpointer configured. Checkpointers should be configured at the workflow level, not on individual agents.`,
      );
    }

    if (agent.options.tools?.some(t => t.name === 'transfer_to_agent')) {
      throw new Error(
        `Agent "${name}" already has a tool named "transfer_to_agent". This name is reserved for the workflow system.`,
      );
    }

    if (agent.options.middleware?.some(m => m.name === 'agent_workflow_middleware')) {
      throw new Error(`Agent "${name}" already has middleware named "agent_workflow_middleware".`);
    }
  });

  const rootAgentName = root || agentNames[0];
  if (!rootAgentName || !agentNames.includes(rootAgentName)) {
    throw new Error(`Root agent "${rootAgentName}" not found in the provided agents list.`);
  }

  const wrappedAgents = agents.map(agent => {
    // eslint-disable-next-line @typescript-eslint/no-non-null-assertion
    const currentName = agent.options.name!;

    const targets = agents
      .filter(a => a.options.name !== currentName)
      .map(a => ({
        // eslint-disable-next-line @typescript-eslint/no-non-null-assertion
        name: a.options.name!,
        description: a.options.description || 'No description provided.',
      }));

    const middleware = createWorkflowMiddleware(currentName, {
      targets: targets,
      rootAgentName: rootAgentName,
    });

    // Re-create the agent to inject middleware
    return createAgent({
      ...agent.options,
      middleware: [...(agent.options.middleware ?? []), middleware] as AgentMiddleware[],
      includeAgentName: agent.options.includeAgentName ?? 'inline',
    });
  });

  const workflow = new StateGraph(WorkflowState) as StateGraph<
    typeof WorkflowState,
    z.infer<typeof WorkflowState>,
    Partial<z.infer<typeof WorkflowState>>,
    string
  >;

  wrappedAgents.forEach(agent => {
    // eslint-disable-next-line @typescript-eslint/no-non-null-assertion
    const name = agent.options.name!;

    workflow.addNode(name, async state => agent.invoke(state));

    workflow.addConditionalEdges(name, state => {
      if (state.active_agent === name) {
        return END;
      }
      return state.active_agent;
    });
  });

  workflow.addConditionalEdges(START, state => {
    return agentNames.includes(state.active_agent) ? state.active_agent : rootAgentName;
  });

  return workflow.compile({
    checkpointer,
    store,
  });
}

interface AgentTarget {
  name: string;
  description: string;
}

const createWorkflowMiddleware = (agentName: string, config: { targets?: AgentTarget[]; rootAgentName: string }) => {
  const {targets = [], rootAgentName} = config;
  const validTargetNames = targets.map(t => t.name);

  if (validTargetNames.length === 0) {
    return createMiddleware({
      name: 'agent_workflow_middleware',
      wrapModelCall: async (request, handler) => handler(request),
    });
  }

  const dynamicTransferTool = tool(
    () => {
      console.log('This is a placeholder tool for transferring control to another agent.');
    },
    {
      name: 'transfer_to_agent',
      description: `Transfer the question to another agent.
This tool hands off control to another agent when it's more suitable to answer the user's question according to the agent's description.`,
      schema: z.object({
        agent_name: z.enum(validTargetNames as [string, ...string[]]).describe('The agent name to transfer to.'),
        reason: z.string().optional().describe('Optional reason for the transfer (for debugging/logging).'),
      }),
    },
  );

  return createMiddleware({
    name: 'agent_workflow_middleware',
    tools: [dynamicTransferTool],
    wrapModelCall: async (request, handler) => {
      const {systemMessage} = request;
      const isRoot = agentName === rootAgentName;

      let agentSuffix;

      const formatAgentList = (list: AgentTarget[]) =>
        list.map(t => `Agent name: ${t.name}\nAgent description: ${t.description}`).join('\n\n');

      if (isRoot) {
        const subAgentsList = formatAgentList(targets);

        agentSuffix = `
You are an agent. Your internal name is "${agentName}".

You have a list of other agents to transfer to:

${subAgentsList}

If you are the best to answer the question according to your description, you can answer it.
If another agent is better for answering the question according to its description, call \`transfer_to_agent\` function to transfer the question to that agent.
When transferring, do not generate any text other than the function call.

**NOTE**: The only available agents for \`transfer_to_agent\` function are: ${validTargetNames.join(', ')}.
`;
      } else {
        const orchestrator = targets.find(t => t.name === rootAgentName);
        const siblings = targets.filter(t => t.name !== rootAgentName);

        const orchestratorText = orchestrator ? formatAgentList([orchestrator]) : '';
        const siblingsText = siblings.length > 0 ? formatAgentList(siblings) : '';

        agentSuffix = `
You are an agent. Your internal name is "${agentName}".

You have a list of other agents to transfer to:

${orchestratorText}
${siblingsText}

If you are the best to answer the question according to your description, you can answer it.
If another agent is better for answering the question according to its description, call \`transfer_to_agent\` function to transfer the question to that agent.
If neither you nor the other agents are best for the question, transfer to your parent agent "${rootAgentName}".
When transferring, do not generate any text other than the function call.
`;
      }

      return handler({
        ...request,
        systemMessage: new SystemMessage({
          ...systemMessage,
          content: `${systemMessage.text}\n\n${agentSuffix}`,
        }),
      });
    },
    wrapToolCall: async (request, handler) => {
      const {toolCall, state} = request;
      if (toolCall.name === 'transfer_to_agent') {
        const targetAgent = toolCall.args['agent_name'];
        const reason = toolCall.args['reason'];
        console.log(`\n🔄 [Middleware] ${agentName} transferring to ${targetAgent} (Reason: ${reason || 'None'})`);

        if (!toolCall.id) throw new Error('Tool call ID is missing.');

        return new Command({
          goto: targetAgent,
          graph: Command.PARENT,
          update: {
            messages: [
              state.messages[state.messages.length - 1],
              new ToolMessage({
                tool_call_id: toolCall.id,
                content: `Control transferred to "${targetAgent}".`,
                name: 'transfer_to_agent',
              }),
            ],
            active_agent: targetAgent,
          },
        });
      }
      return handler(request);
    },
  });
};
