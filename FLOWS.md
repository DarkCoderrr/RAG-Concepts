# Flows: what each script does, step by step

Read each flow top to bottom. Each step: **what happens**, the call that does it, and what comes out with its type.
`[RAM]` = gone when the script ends. `[DISK]` = saved in a folder. `uses model` = an Ollama model file (on disk) is loaded into GPU memory to do that step.

Contents: [step1_basics/01_chat.py](#step1_basics01_chatpy) · [step1_basics/02_prompts_and_chains.py](#step1_basics02_prompts_and_chainspy) · [step1_basics/03_structured_output.py](#step1_basics03_structured_outputpy) · [step2_rag/01_rag_assistant.py](#step2_rag01_rag_assistantpy) · [step2_rag/02_rag_chat.py](#step2_rag02_rag_chatpy) · [step2_rag/03_rag_multi_docs.py](#step2_rag03_rag_multi_docspy) · [step3_agent/01_tools_agent.py](#step3_agent01_tools_agentpy)

## step1_basics/01_chat.py

Talk to the chat model three ways.

```
[1] Model client created
    ChatOllama(model="qwen3.5:9b", temperature=0.3)
    -> llm: ChatOllama object (settings only)   [RAM]
        |
        v
[2] Plain question asked
    llm.invoke("In one sentence, what is LangChain?")    (uses model: qwen3.5:9b)
    -> reply: AIMessage; reply.content (a string) is printed   [RAM]
        |
        v
[3] System + human messages sent
    llm.invoke([SystemMessage(...), HumanMessage(...)])    (uses model: qwen3.5:9b)
    -> AIMessage; .content printed as 2 bullet points   [RAM]
        |
        v
[4] Answer streamed
    llm.stream("Name three uses of LLMs...")    (uses model: qwen3.5:9b)
    -> many AIMessageChunk pieces, each .content printed as it arrives   [RAM]
```

## step1_basics/02_prompts_and_chains.py

Templates, the | pipe, batch, and two chains joined.

```
[1] Model client created
    ChatOllama(model=MODEL, temperature=0.3)
    -> llm: ChatOllama object   [RAM]
        |
        v
[2] Prompt template made
    ChatPromptTemplate.from_messages([system {audience}, human {topic}])
    -> explain_prompt: template with 2 blanks   [RAM]
        |
        v
[3] Chain built
    explain_prompt | llm | StrOutputParser()
    -> explain_chain: RunnableSequence (a recipe, nothing runs yet)   [RAM]
        |
        v
[4] One topic explained
    explain_chain.invoke({"audience": ..., "topic": ...})    (uses model: qwen3.5:9b)
    -> string, printed   [RAM]
        |
        v
[5] Two inputs at once
    explain_chain.batch([dict, dict])    (uses model: qwen3.5:9b)
    -> results: list of 2 strings   [RAM]
        |
        v
[6] Quiz chain built
    explain_chain | lambda -> {"text"} | quiz_prompt | llm | StrOutputParser()
    -> full_chain: RunnableSequence   [RAM]
        |
        v
[7] Explained, then turned into a quiz
    full_chain.invoke({...})    (uses model: qwen3.5:9b)
    -> explanation string -> dict {"text"} -> quiz string, printed   [RAM]
```

## step1_basics/03_structured_output.py

Get typed data back instead of free text.

```
[1] Schema defined
    class SupportTicket(BaseModel)
    -> fields: category, urgency (1-5), product, summary   [RAM]
        |
        v
[2] Extractor chain built
    prompt | llm.with_structured_output(SupportTicket)
    -> extractor: RunnableSequence   [RAM]
        |
        v
[3] Each of 3 emails sent
    extractor.invoke({"message": email})    (uses model: qwen3.5:9b)
    -> ticket: SupportTicket object (not a string)   [RAM]
        |
        v
[4] Ticket printed
    ticket.model_dump()
    -> dict, printed   [RAM]
```

## step2_rag/01_rag_assistant.py

Full RAG on 1 page, 2 fixed questions. Nothing saved.

```
[1] URL loaded
    WebBaseLoader(URLS).load()
    -> docs: list of 1 Document (page text string + source URL)   [RAM]
        |
        v
[2] Chunks created
    splitter.split_documents(docs)
    -> chunks: list of Documents, each a string of <=1000 characters   [RAM]
        |
        v
[3] Chunks converted to vectors
    Chroma.from_documents(chunks, embeddings)    (uses model: nomic-embed-text)
    -> store: Chroma with each chunk + its vector (768 floats)   [RAM]
        |
        v
[4] Question asked
    ask("What is a vector store used for?")
    -> question: string   [RAM]
        |
        v
[5] 3 closest chunks found
    retriever.invoke(question)    (uses model: nomic-embed-text)
    -> found: list of 3 Documents   [RAM]
        |
        v
[6] Chunks + question put into the prompt
    prompt fills {context} and {question}
    -> 2 chat messages (system + human)   [RAM]
        |
        v
[7] Model writes the answer
    llm then StrOutputParser()    (uses model: qwen3.5:9b)
    -> answer: string, printed with the source URLs   [RAM]
```

## step2_rag/02_rag_chat.py

Same RAG, but the store is saved to disk and you type the questions.

```
[1] Saved store opened
    Chroma(persist_directory="chroma_db", embedding_function=embeddings)
    -> store: Chroma linked to the chroma_db folder   [DISK]
        |
        v
[2] First run only: URL loaded, chunks created
    WebBaseLoader(URLS).load() then split_documents(docs)
    -> chunks: list of Documents (strings <=1000 chars)   [RAM]
        |
        v
[3] First run only: chunks converted to vectors and saved
    store.add_documents(chunks)    (uses model: nomic-embed-text)
    -> text + vectors written to chroma_db/   [DISK]
        |
        v
[4] Retriever + answer chain ready
    store.as_retriever(k=3);  prompt | llm | StrOutputParser()
    -> retriever, answer_chain   [RAM]
        |
        v
[5] You type a question (loop)
    input("Your question (or exit): ")
    -> question: string   [RAM]
        |
        v
[6] 3 closest chunks found
    retriever.invoke(question)    (uses model: nomic-embed-text)
    -> found: list of 3 Documents, read from chroma_db/   [RAM]
        |
        v
[7] Model writes the answer
    answer_chain.invoke({"context": ..., "question": ...})    (uses model: qwen3.5:9b)
    -> answer: string + sources printed, then back to the question   [RAM]
```

## step2_rag/03_rag_multi_docs.py

Same as 02 over 5 pages, its own store, k=4, chunk count per source.

```
[1] Saved store opened
    Chroma(persist_directory="chroma_db_multi", ...)
    -> store: Chroma linked to the chroma_db_multi folder   [DISK]
        |
        v
[2] First run only: 5 URLs loaded, chunks created
    WebBaseLoader(URLS).load() then split_documents(docs)
    -> docs: list of 5 Documents -> chunks: list of Documents   [RAM]
        |
        v
[3] First run only: chunks converted to vectors and saved
    store.add_documents(chunks)    (uses model: nomic-embed-text)
    -> text + vectors written to chroma_db_multi/   [DISK]
        |
        v
[4] Retriever + answer chain ready
    store.as_retriever(k=4);  prompt | llm | StrOutputParser()
    -> retriever, answer_chain   [RAM]
        |
        v
[5] You type a question (loop)
    input("Your question (or exit): ")
    -> question: string   [RAM]
        |
        v
[6] 4 closest chunks found
    retriever.invoke(question)    (uses model: nomic-embed-text)
    -> found: list of 4 Documents   [RAM]
        |
        v
[7] Model writes the answer
    answer_chain.invoke({...});  Counter(sources)    (uses model: qwen3.5:9b)
    -> answer: string + each source with its chunk count, then back to the question   [RAM]
```

## step3_agent/01_tools_agent.py

The model picks which tool to call. Reuses the store from step2 03.

```
[1] Saved store opened
    Chroma(persist_directory=".../step2_rag/chroma_db_multi", ...)
    -> store, then retriever (k=3)   [DISK]
        |
        v
[2] Tools defined
    @tool multiply, word_count, search_langchain_docs
    -> 3 tool objects (name + docstring + argument types)   [RAM]
        |
        v
[3] Agent built
    create_agent(model=llm, tools=[...], system_prompt=...)
    -> agent: a loop of model -> tool -> model   [RAM]
        |
        v
[4] Question asked
    agent.invoke({"messages": [{"role": "user", "content": question}]})
    -> the loop starts   [RAM]
        |
        v
[5] Model decides
    llm sees the question + the tool list    (uses model: qwen3.5:9b)
    -> AIMessage with tool_calls (or the final answer)   [RAM]
        |
        v
[6] Tool runs, result goes back to the model
    e.g. multiply(12.5, 8) or search_langchain_docs(query)
    -> ToolMessage with the result; repeat until the model answers   [RAM]
        |
        v
[7] Every step printed
    result["messages"]
    -> list: HumanMessage, AIMessage (tool call), ToolMessage, AIMessage (final)   [RAM]
```
