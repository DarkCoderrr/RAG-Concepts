# Flows: what each script does, step by step

Read each flow top to bottom. Each step: **what happens**, the call that does it, and what comes out with its type.
`[RAM]` = gone when the script ends. `[DISK]` = saved in a folder. `uses model` = an Ollama model file (on disk) is loaded into GPU memory to do that step.

Contents: [step1_basics/01_chat.py](#step1_basics01_chatpy) · [step1_basics/02_prompts_and_chains.py](#step1_basics02_prompts_and_chainspy) · [step1_basics/03_structured_output.py](#step1_basics03_structured_outputpy) · [step2_rag/01_rag_assistant.py](#step2_rag01_rag_assistantpy) · [step2_rag/02_rag_chat.py](#step2_rag02_rag_chatpy) · [step2_rag/03_rag_multi_docs.py](#step2_rag03_rag_multi_docspy) · [step3_lcel/01_runnables.py](#step3_lcel01_runnablespy) · [step3_lcel/02_parallel_and_branch.py](#step3_lcel02_parallel_and_branchpy) · [step3_lcel/03_fallbacks_retry.py](#step3_lcel03_fallbacks_retrypy) · [step3_lcel/04_rag_as_one_chain.py](#step3_lcel04_rag_as_one_chainpy) · [step4_parsers_streaming/01_parsers.py](#step4_parsers_streaming01_parserspy) · [step4_parsers_streaming/02_streaming.py](#step4_parsers_streaming02_streamingpy) · [step4_parsers_streaming/03_callbacks.py](#step4_parsers_streaming03_callbackspy) · [step5_chat_history/01_manual_history.py](#step5_chat_history01_manual_historypy) · [step5_chat_history/02_message_history.py](#step5_chat_history02_message_historypy) · [step5_chat_history/03_trim_and_summarize.py](#step5_chat_history03_trim_and_summarizepy) · [step5_chat_history/04_chat_with_docs.py](#step5_chat_history04_chat_with_docspy) · [step6_tools/01_define_tools.py](#step6_tools01_define_toolspy) · [step6_tools/02_bind_tools.py](#step6_tools02_bind_toolspy) · [step6_tools/03_tool_loop_by_hand.py](#step6_tools03_tool_loop_by_handpy) · [step7_retrieval/01_loaders.py](#step7_retrieval01_loaderspy) · [step7_retrieval/02_splitters.py](#step7_retrieval02_splitterspy) · [step7_retrieval/03_retrievers.py](#step7_retrieval03_retrieverspy) · [step7_retrieval/04_better_retrieval.py](#step7_retrieval04_better_retrievalpy) · [step7_retrieval/05_check_answers.py](#step7_retrieval05_check_answerspy)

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

## step3_lcel/01_runnables.py

Every piece is a Runnable. Your own function, passthrough, .assign().

```
[1] Own function wrapped
    RunnableLambda(lambda text: text.upper() + "!")
    -> shout: Runnable; invoke("hello") -> "HELLO!", batch -> list   [RAM]
        |
        v
[2] Two functions piped
    shout | count_chars
    -> RunnableSequence; "hello" -> "HELLO!" -> 6 (int)   [RAM]
        |
        v
[3] Input passed through
    RunnablePassthrough().invoke({"topic": "LCEL"})
    -> the same dict, unchanged   [RAM]
        |
        v
[4] Key added to the dict
    RunnablePassthrough.assign(length=...)
    -> {"topic": "LCEL", "length": 4}   [RAM]
        |
        v
[5] Model answer added, then word count added
    .assign(answer=prompt | llm | parser) | .assign(words=...)    (uses model: qwen3.5:9b)
    -> dict {"topic", "answer": string, "words": int}, printed   [RAM]
```

## step3_lcel/02_parallel_and_branch.py

Two chains at once, then pick a chain by the question.

```
[1] Pros and cons chains built
    make_chain("List 2 pros...") / make_chain("List 2 cons...")
    -> pros, cons: RunnableSequence each   [RAM]
        |
        v
[2] Both run on the same topic
    RunnableParallel(pros=pros, cons=cons).invoke({"topic": ...})    (uses model: qwen3.5:9b)
    -> dict {"pros": string, "cons": string}, printed   [RAM]
        |
        v
[3] Classifier + 2 answer chains built
    classify, code_answer, other_answer
    -> 3 RunnableSequence   [RAM]
        |
        v
[4] Branch built
    RunnableBranch((is "code"?, code_answer), other_answer)
    -> route: picks the first condition that is True, else the default   [RAM]
        |
        v
[5] Question classified
    {"kind": classify, "question": ...}    (uses model: qwen3.5:9b)
    -> dict {"kind": "code" or "other", "question": string}   [RAM]
        |
        v
[6] Matching chain answers
    route.invoke(dict)    (uses model: qwen3.5:9b)
    -> answer: string, printed (2 questions, 2 routes)   [RAM]
```

## step3_lcel/03_fallbacks_retry.py

What happens when a step fails: fallback, retry, config.

```
[1] Broken model + good model created
    ChatOllama(model="no-such-model"), ChatOllama(model=MODEL)
    -> 2 ChatOllama objects (settings only)   [RAM]
        |
        v
[2] Broken model fails, fallback answers
    broken_llm.with_fallbacks([good_llm]) in prompt | ... | parser    (uses model: qwen3.5:9b)
    -> string, printed (the error is caught, not shown)   [RAM]
        |
        v
[3] Flaky step retried
    RunnableLambda(flaky).with_retry(stop_after_attempt=3)
    -> attempts 1 and 2 raise ConnectionError, attempt 3 returns a string   [RAM]
        |
        v
[4] Name and tags attached
    chain.with_config(run_name="what_is_chain", tags=[...])
    -> named: same chain + settings that show up in traces   [RAM]
        |
        v
[5] Two topics, one at a time
    named.batch([...], config={"max_concurrency": 1})    (uses model: qwen3.5:9b)
    -> list of 2 strings, printed   [RAM]
```

## step3_lcel/04_rag_as_one_chain.py

The step 2 RAG ask() rebuilt as a single chain.

```
[1] URL loaded, split, embedded
    WebBaseLoader -> splitter -> Chroma.from_documents    (uses model: nomic-embed-text)
    -> store, retriever (k=3)   [RAM]
        |
        v
[2] RAG chain built
    .assign(docs=retriever) | .assign(answer={context, question} | prompt | llm | parser)
    -> rag_chain: RunnableSequence (nothing runs yet)   [RAM]
        |
        v
[3] Question goes in
    rag_chain.invoke({"question": ...})
    -> dict {"question"}   [RAM]
        |
        v
[4] 3 closest chunks added
    retriever.invoke(question)    (uses model: nomic-embed-text)
    -> dict {"question", "docs": list of 3 Documents}   [RAM]
        |
        v
[5] Answer added
    join_docs -> prompt -> llm -> StrOutputParser    (uses model: qwen3.5:9b)
    -> dict {"question", "docs", "answer": string}; answer + sources printed   [RAM]
        |
        v
[6] Two more questions at once
    rag_chain.batch([...])    (uses model: nomic-embed-text, qwen3.5:9b)
    -> list of 2 dicts, each answer printed   [RAM]
```

## step4_parsers_streaming/01_parsers.py

Turn the model's reply into a string, a dict or a Book object.

```
[1] Schema defined
    class Book(BaseModel)
    -> fields: title, author, year (int)   [RAM]
        |
        v
[2] Reply turned into a string
    StrOutputParser().invoke(reply)    (uses model: qwen3.5:9b)
    -> text: string, printed   [RAM]
        |
        v
[3] JSON instructions put into the prompt
    prompt.partial(format_instructions=parser.get_format_instructions())
    -> json_prompt: template with 1 blank left, {book}   [RAM]
        |
        v
[4] Reply turned into a dict
    json_prompt | llm | JsonOutputParser    (uses model: qwen3.5:9b)
    -> book_dict: dict, printed   [RAM]
        |
        v
[5] Reply turned into a Book
    book_prompt | llm | PydanticOutputParser    (uses model: qwen3.5:9b)
    -> book: Book object (types checked)   [RAM]
        |
        v
[6] Bad reply tested (year is text)
    parser.invoke(bad_reply)
    -> JsonOutputParser: dict; PydanticOutputParser: OutputParserException   [RAM]
        |
        v
[7] Same job without a parser
    llm.with_structured_output(Book).invoke(...)    (uses model: qwen3.5:9b)
    -> book: Book object, printed   [RAM]
```

## step4_parsers_streaming/02_streaming.py

Show the answer while it is being written, then watch each step.

```
[1] Chain built
    prompt | llm | StrOutputParser()
    -> chain: RunnableSequence (nothing runs yet)   [RAM]
        |
        v
[2] Answer streamed
    chain.stream({...})    (uses model: qwen3.5:9b)
    -> many short strings, each printed as it arrives   [RAM]
        |
        v
[3] Answer streamed, async version
    async for piece in chain.astream({...})    (uses model: qwen3.5:9b)
    -> the same short strings, printed   [RAM]
        |
        v
[4] Every step reported
    chain.astream_events({...}, version="v2")    (uses model: qwen3.5:9b)
    -> one dict per event {"event", "name", "data", ...}; start/end printed, pieces counted   [RAM]
```

## step4_parsers_streaming/03_callbacks.py

Your own methods get called when each step starts and ends.

```
[1] Handler class defined
    class StepLogger(BaseCallbackHandler)
    -> 4 methods: chain start/end, model start/end   [RAM]
        |
        v
[2] Chain built
    prompt | llm | StrOutputParser()
    -> chain: RunnableSequence   [RAM]
        |
        v
[3] Chain runs with the handler
    chain.invoke({...}, config={"callbacks": [StepLogger()]})    (uses model: qwen3.5:9b)
    -> answer: string; the handler prints each step on the way   [RAM]
        |
        v
[4] Model finishes
    on_llm_end(response, run_id=...)
    -> seconds: float and output_tokens: int, printed   [RAM]
        |
        v
[5] Handler attached to the chain
    chain.with_config(run_name="my_chain", callbacks=[...])    (uses model: qwen3.5:9b)
    -> logged_chain: same chain, every call is logged   [RAM]
```

## step5_chat_history/01_manual_history.py

```
[1] Empty history made
    history = []
    -> list   [RAM]
        |
        v
[2] Question asked
    chain.invoke({"history": history, "question": question})    (uses model: qwen3.5:9b)
    -> answer: str   [RAM]
        |
        v
[3] Question and answer saved
    history.append(HumanMessage(...)), history.append(AIMessage(...))
    -> history: list, 2 messages longer; sent again next time   [RAM]
```

## step5_chat_history/02_message_history.py

```
[1] Message arrives with a session id
    chat("user-1", "What is my name?")
    -> session_id: str, question: str   [RAM]
        |
        v
[2] That user's history found (or created)
    histories[session_id]
    -> history: list of messages   [RAM]
        |
        v
[3] Question asked, then saved in the same list
    chain.invoke({"history": history, ...})    (uses model: qwen3.5:9b)
    -> answer: str   [RAM]
```

## step5_chat_history/03_trim_and_summarize.py

```
[1] Long history
    -> history: list of 6 messages   [RAM]
        |
        v
[2] Way 1: trim
    trim_messages(history, max_tokens=4, token_counter=len, ...)
    -> recent: list of the last 4 messages   [RAM]
        |
        v
[3] Way 2: summarize the old messages
    llm.invoke("Summarize this chat..." + old messages)    (uses model: qwen3.5:9b)
    -> summary: str   [RAM]
        |
        v
[4] Summary + newest messages
    [SystemMessage(summary)] + newest
    -> short_history: list of 3 messages   [RAM]
```

## step5_chat_history/04_chat_with_docs.py

```
[1] Page loaded, split, stored (same as step 2)
    -> retriever   [RAM]
        |
        v
[2] Follow-up question rewritten
    rewrite_chain.invoke({"history": ..., "question": "How do I create one?"})    (uses model: qwen3.5:9b)
    -> search_question: str, a full question   [RAM]
        |
        v
[3] Documents searched
    retriever.invoke(search_question)    (uses model: nomic-embed-text)
    -> found: list of 3 Documents   [RAM]
        |
        v
[4] Answer written
    answer_chain.invoke({"context": ..., "history": ..., "question": ...})    (uses model: qwen3.5:9b)
    -> answer: str, saved in history   [RAM]
```

## step6_tools/01_define_tools.py

Turn a function into a tool and run it. No model is used.

```
[1] Tool defined
    @tool def get_order_status(order_id: int) -> str
    -> get_order_status: tool object (name + docstring + argument types)   [RAM]
        |
        v
[2] Label printed
    get_order_status.name / .description / .args
    -> string, string, dict   [RAM]
        |
        v
[3] Tool run by us
    get_order_status.invoke({"order_id": 101})
    -> str: "shipped, arrives Friday"   [RAM]
```

## step6_tools/02_bind_tools.py

The model asks for the tool. The tool does not run in this script.

```
[1] Tool's label given to the model
    llm.bind_tools([get_order_status])
    -> llm_with_tools: a new model object; llm is unchanged   [RAM]
        |
        v
[2] Question that needs the tool
    llm_with_tools.invoke("Where is my order 101?")    (uses model: qwen3.5:9b)
    -> reply: AIMessage; content is usually empty, tool_calls has 1 request (list of dicts)   [RAM]
        |
        v
[3] Question that needs no tool
    llm_with_tools.invoke("Say hello in one short sentence.")    (uses model: qwen3.5:9b)
    -> reply: AIMessage; content has the answer, tool_calls is []   [RAM]
```

## step6_tools/03_tool_loop_by_hand.py

Run the tool the model asks for, and give it the result.

```
[1] Tools listed by name
    tools = {"get_order_status": ..., "multiply": ...}
    -> dict: name -> tool   [RAM]
        |
        v
[2] Conversation started
    messages = [HumanMessage(question)]
    -> list with 1 message   [RAM]
        |
        v
[3] Model decides
    llm_with_tools.invoke(messages)    (uses model: qwen3.5:9b)
    -> reply: AIMessage, added to messages   [RAM]
        |
        v
[4] Any tool wanted?
    if not reply.tool_calls:
    -> No: print reply.content and stop. Yes: go to [5]
        |
        v
[5] Tool run by our code
    tools[call["name"]].invoke(call)
    -> result: ToolMessage, added to messages   [RAM]
        |
        v
    back to [3], at most 5 rounds
```

## step7_retrieval/01_loaders.py

Four kinds of files, all loaded into Documents. No model is used.

```
[1] Text file loaded
    TextLoader("data/faq.txt").load()
    -> list of 1 Document (the whole file)   [RAM]
        |
        v
[2] PDF loaded
    PyPDFLoader("data/shop_policy.pdf").load()
    -> list of 2 Documents (1 per page, page number in metadata)   [RAM]
        |
        v
[3] CSV loaded
    CSVLoader("data/products.csv").load()
    -> list of 4 Documents (1 per row)   [RAM]
        |
        v
[4] Folder loaded
    DirectoryLoader("data", glob="*.txt", loader_cls=TextLoader).load()
    -> list of 2 Documents (1 per .txt file)   [RAM]
```

## step7_retrieval/02_splitters.py

The same text cut in different ways. No model is used.

```
[1] Text cut into small, then bigger chunks
    RecursiveCharacterTextSplitter(chunk_size=60 / 120).split_text(TEXT)
    -> list of 4 strings / list of 2 strings   [RAM]
        |
        v
[2] Overlap added
    chunk_size=60, chunk_overlap=20
    -> list of 5 strings; the end of one is repeated in the next   [RAM]
        |
        v
[3] Simple splitter tried
    CharacterTextSplitter(chunk_size=60).split_text(TEXT)
    -> list of 1 string (no blank line to cut at)   [RAM]
```

## step7_retrieval/03_retrievers.py

One store, four ways to search it.

```
[1] Files loaded, split and stored
    Chroma.from_documents(load_chunks(), ...)    (uses model: nomic-embed-text)
    -> store: Chroma   [RAM]
        |
        v
[2] Similarity
    as_retriever(search_kwargs={"k": 3})    (uses model: nomic-embed-text)
    -> the 3 closest Documents   [RAM]
        |
        v
[3] MMR
    as_retriever(search_type="mmr", ... "fetch_k": 6)    (uses model: nomic-embed-text)
    -> 3 Documents out of the 6 closest, not too much alike   [RAM]
        |
        v
[4] Minimum score
    search_type="similarity_score_threshold", "score_threshold": LIMIT    (uses model: nomic-embed-text)
    -> 0 to 3 Documents   [RAM]
        |
        v
[5] Metadata filter
    "filter": {"kind": "product"}    (uses model: nomic-embed-text)
    -> 1 Document, always a product   [RAM]
```

## step7_retrieval/04_better_retrieval.py

Find chunks that plain vector search misses.

```
[1] Three retrievers built
    vector (Chroma), keyword (BM25Retriever), hybrid (EnsembleRetriever)    (uses model: nomic-embed-text)
    -> 3 retrievers   [RAM]
        |
        v
[2] Same question sent to all three
    .invoke("What does E42 mean?")    (uses model: nomic-embed-text, not for keyword)
    -> list of Documents each, first 2 printed   [RAM]
        |
        v
[3] Question written in 3 other ways
    rephrase.invoke({"question": ...})    (uses model: qwen3.5:9b)
    -> string with 3 lines -> questions: list of 4 strings   [RAM]
        |
        v
[4] Search with each question
    vector.invoke(q)    (uses model: nomic-embed-text)
    -> found: dict of text -> Document, no chunk twice   [RAM]
```

## step7_retrieval/05_check_answers.py

Count how often the right chunk is found.

```
[1] Test questions written
    TESTS
    -> list of 8 pairs (question, words that must be found)   [RAM]
        |
        v
[2] Store built with one setup
    check("small-k1", chunk_size=200, k=1)    (uses model: nomic-embed-text)
    -> retriever   [RAM]
        |
        v
[3] Every question searched
    must_have in doc.page_content
    -> ok: True or False, printed   [RAM]
        |
        v
[4] Score printed, next setup tested
    -> passed: int out of 8, for 3 setups   [RAM]
```
