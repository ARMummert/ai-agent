# Design Decisions, Tradeoffs, and Alternatives

**Status**: Draft
**Author**: ARMummert
**Date**: 2021-03-24

### Purpose

The purpose of this document is to explain the design decisions and tradeoffs made in the project. I have also included
some alternatives that I considered.

### Architecture Design Decisions

#### LangGraph Agent

I chose LangGraph because this AI Agent will be the base for another project I am building. The project, Oversight, 
requires explicit, stateful workflows with conditional transitions. It also needs bounded diagnostic loops, 
checkpointing, and human-in-the-loop feedback. Nodes and edges in LangGraph also define the permitted command execution
paths. 

For Oversight, I need control over the flow of an investigation, not just control over what tools an LLM can call.
I able to define the permitted command execution path which is important for the Oversight project. The tradeoff is
that I have to design and maintain the graph, state contract, termination conditions, and recovery behavior myself.
I accepted this tradeoff explicit workflow state is more important to Oversight than minimizing the amount of code.

**Alternatives**:

**CrewAI** 

I did not choose CrewAI because the initial Oversight project does not a team of role-based agents delegating tasks.
Introducing agent delegation would increase the number of interactions I have to test and could increase the inference
demand on the local Phi-4 runtime. I would rather organize the initial agent into explicit nodes and edges than 
maintain multiple agents. 

**Claude Agent SDK**

I did not choose Claude Agent SDK because Oversight does not need general-purpose file editing or shell access. I
would have to constrain the agent to only the commands I need to execute. I accepted this tradeoff because Oversight
should not be able to execute shell commands or have file ediiting access. 

**Google Agent Development Kit (ADK)**

I did not choose Google ADK because I have no need for its agent-team or Google ecosystem capabilities. Although, 
Google ADK offers graph workflows, state, and local Ollama models and would be a strong consideration for the future 
of Oversight. 

**Pydantic AI**

I did not choose Pydantic AI because my primary requirement is explicit, stateful workflow orchestration with 
checkpointing and human-in-the-loop interrupts. Although Pydantic AI supports type-safe graph workflows and integrates 
with durable execution engines, I prefer LangGraph's approach to state management and workflow recovery. LangGraph also
allows me to retain Pydantic models for schema validation without adopting Pydantic AI as the primary agent framework.

**AWS Strands**

I did not choose AWS Strands because I prefer to implement a single stateful diagnostic workflow rather than adopt a 
primarily model-driven agent architecture. Although Strands supports explicit graph workflows, session persistence, 
and local inference through Ollama, I prefer LangGraph's StateGraph abstraction and its checkpointing and interrupt 
mechanisms. The tradeoff is that LangGraph requires me to explicitly define and maintain more of the workflow logic, 
but this provides the level of architectural control I want for Oversight.


### Agent Classification

The agent classification for this project is a model-based, goal-based agent with governed learning capabilities.
According to Russell and Norvig, a model-based agent maintains an internal representation of its environment, while a 
goal-based agent uses this representation to evaluate possible actions and reason about the objectives. I chose this 
architecture because the Oversight project needs to consider current asset states, historical telemetry, statistical
anomalies, and domain-specific knowledge to make decisions. Oversight also implements a consciousness loop, which
evaluates historical outcomes and proposes improvements to anomaly detection and diagnostic performance. However, 
rather than permitting the agent to independently modify its operational behavior, I chose a governed learning 
mechanism that requires independent validation and explicit human authorization before proposed configuration changes 
are applied.

### Agent Topology

I chose a single-agent topology because a multi-agent system would introduce additional inter-agent communication and
complexity. For the initial agent, I do not need this additional overhead. 

### Agent Reasoning Pattern

I chose a bounded, ReAct-style reasoning pattern because the Oversight project needs to iteratively evaluate
information, retrieve additional data, and refine its decision-making.  I did not choose linear prompt chaining because 
it would limit the agent's ability to investigate unexpected conditions. I also did not choose unrestricted ReAct. This
is because it could introduce excessive iterations, inference latency, and resource consumption. The tradeoff is 
gaining more control over the agent's behavior over limiting the depth of the reasoning process.

### LLM

I chose Microsoft's Phi-4-mini as the primary reasoning engine because the Oversight project needs a locally hosted 
LLM capable of handling complex reasoning tasks. I found Phi-4 preferrable over larger models because I want to balance
the reasoning against memory constraints. The tradeoff is that Phi-4 places additional demands on the system and may
limit reasoning capabilities; however, I believe this is worthwhile.

### Inference Runtime – Ollama

I chose Ollama because it provides a straightforward way to deploy, configure, and manage a local Ollam server.
Ollama also provides a local API and integrates with the LangChain ecosystem through the `langchain_ollama` package. 
The tradeoff is that I have to manage the Ollama server and ensure it is running, but this is acceptable for the 
local-first design of the Oversight project. Ollama also supports my local-first architecture by allowing the inference
to remain within the deployment environment when configured to operate locally.
