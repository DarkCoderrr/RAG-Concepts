# Step 8: build your own study buddy

An app that answers questions about your PDFs, shows the page it used, and quizzes you.
The files have the imports and the function names. You fill in the lines marked `TODO`.

## Before you start

```powershell
pip install pypdf      # skip this if you installed it in step 7
cd step8_project
```

You also need Ollama running with `qwen3.5:9b` and `nomic-embed-text`, as in step 2.

## The four parts

Do them in order, because each part uses the one before it.

| Part | You build | Look back at | Check |
|---|---|---|---|
| 1 `part1_index.py` | Read the PDFs and save them in Chroma | steps 2, 7 | `python check.py 1` |
| 2 `part2_answer.py` | Answers with memory, streaming and sources | steps 4, 5 | `python check.py 2` |
| 3 `part3_quiz.py` | A quiz made from the PDFs | step 1 | `python check.py 3` |
| 4 `part4_study_buddy.py` | The model picks: answer or quiz | step 6 | `python check.py 4` |

For each part: fill in one `TODO`, delete its `raise NotImplementedError` line, run the check.
`NEXT` means a TODO is left, `PASS` means it works, `FAIL` comes with a hint.

## How it fits together

```
your message -> model picks a tool
                  |-> answer_question -> rewrite -> search -> streamed answer + sources
                  |-> start_quiz      -> search -> Quiz object -> questions in the terminal
                  |-> no tool         -> a normal reply
```

## Use your own PDFs

Copy them into `pdfs/`, delete the `chroma_db` folder, and run part 1 again.
Scanned PDFs (pictures of pages) give no text, so use PDFs where you can select the text.

## Try it

- Let the user choose how many quiz questions they get.
- Trim the history when it gets long (step 5).
- Use a better retriever from step 7.
