import 'dotenv/config'
import { AIMessage, BaseMessage, HumanMessage } from '@langchain/core/messages';
import { tool } from '@langchain/core/tools';
import { ChatGoogleGenerativeAI } from '@langchain/google-genai';
import { createAgent } from 'langchain';
import * as readline from 'readline';
import { z } from 'zod/v4';


import { createAgentWorkflow } from './workflow/index.js';

const executeSql = tool(
  async ({sql_query}) => {
    console.log(`  [DB] Executing: ${sql_query}`);
    return sql_query.toLowerCase().includes('region')
      ? 'Product: A, Sales: 100, Region: North\nProduct: B, Sales: 200, Region: South'
      : 'Product: A, Sales: 100\nProduct: B, Sales: 200';
  },
  {name: 'execute_sql', description: 'Executes SQL.', schema: z.object({sql_query: z.string()})},
);

const generateSql = tool(
  async ({question}) => {
    console.log(`  [NL2SQL] Generating SQL for question: ${question}`);
    return question.toLowerCase().includes('region')
      ? 'SELECT product, sales, region FROM sales_data;'
      : 'SELECT product, sales FROM sales_data;';
  },
  {name: 'generate_sql', description: 'Generates SQL.', schema: z.object({question: z.string()})},
);

const generateChart = tool(
  async ({data}) => {
    console.log(`  [Viz] Generating chart for data length: ${data.length}`);
    return `[Chart Generated for: ${data}]`;
  },
  {name: 'generate_chart', description: 'Generates chart.', schema: z.object({data: z.string()})},
);

const llm = new ChatGoogleGenerativeAI({
  model: 'gemini-2.5-flash',
  temperature: 0,
});

const rootAgent = createAgent({
  name: 'root_agent',
  model: llm,
  description:
    'The Orchestrator. Responsible for receiving user requests, planning the workflow, and delegating to specialized agents.',
  tools: [executeSql],
  systemPrompt: `You are the Orchestrator. Delegate tasks to specialized agents.`,
});

const nl2sqlAgent = createAgent({
  name: 'nl2sql_agent',
  model: llm,
  description: 'Converts natural language questions into SQL queries. Use this when the user asks for data.',
  tools: [generateSql],
  systemPrompt: `Convert text to SQL. If 'region' is mentioned, select region.`,
});

const vizAgent = createAgent({
  name: 'viz_agent',
  model: llm,
  description: 'Generates charts and visualizations from data. Use this when the user asks to see a graph or chart.',
  tools: [generateChart],
  systemPrompt: `Visualize data. If data has no Region, return control to root_agent.`,
});

const summaryAgent = createAgent({
  name: 'summary_agent',
  model: llm,
  description: 'Summarizes data and findings into concise text. Use this to provide a final answer or summary.',
  tools: [],
  systemPrompt: `Summarize data.`,
});

const app = createAgentWorkflow({
  agents: [rootAgent, nl2sqlAgent, vizAgent, summaryAgent],
  root: 'root_agent',
});

async function main() {
  console.log('--- Starting Agent Workflow (Interactive) ---');
  console.log('Type "exit" to quit.\n');

  const rl = readline.createInterface({input: process.stdin, output: process.stdout});
  const conversationHistory: BaseMessage[] = [];
  let currentAgent = 'root_agent';

  const askQuestion = () => {
    rl.question(`User (talking to ${currentAgent}): `, async input => {
      if (input.toLowerCase() === 'exit') {
        rl.close();
        return;
      }

      const userMessage = new HumanMessage(input);
      conversationHistory.push(userMessage);

      try {
        const stream = await app.stream(
          {messages: conversationHistory, active_agent: currentAgent},
          {recursionLimit: 20},
        );

        for await (const chunk of stream) {
          for (const [node, update] of Object.entries(chunk)) {
            currentAgent = node;

            const messages = update.messages as BaseMessage[] | undefined;

            if (messages && Array.isArray(messages)) {
              const newMessages = messages;
              newMessages.forEach(msg => {
                if (!conversationHistory.includes(msg)) conversationHistory.push(msg);
              });

              if (newMessages.length > 0) {
                const lastMsg = newMessages[newMessages.length - 1] as AIMessage;
                if (lastMsg.content) {
                  const content =
                    typeof lastMsg.content === 'string' ? lastMsg.content : JSON.stringify(lastMsg.content);
                  console.log(`[${node}] 💬 ${content.trim()}`);
                }
              }
            }
          }
        }
      } catch (error) {
        console.error('Error:', error);
      }
      console.log('-'.repeat(50));
      askQuestion();
    });
  };

  askQuestion();
}

main().catch(console.error);
