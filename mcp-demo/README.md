# In-class Activity 22 – MCP and the Python SDK

Alec Ramoski · AI Driven App Development

A scikit-learn iris classifier, served with FastAPI (`api.py`) and wrapped as MCP tools (`mcp_server.py`). `client.py` plays the part of the AI app.

```bash
uv run create_model.py       # trains and saves iris_model.joblib
uv run fastapi dev api.py    # terminal 1: leave running
uv run client.py             # terminal 2: starts the MCP server, lists tools, calls one
```

## Part 3: Serve it with FastAPI

`POST /predict` in `/docs` with `{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}` returns `{"species": "setosa"}`.

![predict in /docs](screenshots/01_docs_predict_setosa.png)

## Part 4: Wrap it as an MCP tool

**Compare `classify_iris` in mcp_server.py with `predict` in api.py. Which one does the actual prediction? What does the MCP version add?**

`predict` in `api.py` does the actual prediction: it loads the model and calls `model.predict()`. `classify_iris` never touches the model. It just forwards the four measurements to the API with `httpx.post` and returns the answer as a sentence. What MCP adds is a layer of description an AI app can read: a tool name, a plain-English docstring saying what the tool does and what it returns, and typed inputs that become a JSON schema. That lets an LLM discover the tool and decide on its own when and how to call it, without anyone writing integration code for that specific app.

## Part 5: Be the AI app

![client output](screenshots/02_client_classify.png)

**The client printed a tool name, a description and its inputs without reading my code. Where in mcp_server.py did each one come from?**

- **Tool name:** the Python function name, `classify_iris`, registered by the `@mcp.tool()` decorator.
- **Description:** the function's docstring.
- **Inputs:** the function's parameters and their type hints (`sepal_length: float`, ...). The SDK turns them into a JSON schema, which is why each shows up as `'type': 'number'` with a title.

**Both /docs and this output describe the same model. Who is each one written for?**

`/docs` is written for human developers: it's an interactive web page where a person reads the endpoints, fills in JSON and clicks "Try it out." The MCP tool listing is written for an AI model: it's machine-readable text that an LLM reads at runtime to decide which tool to call and what arguments to pass.

**Changing the docstring to `"""Does a calculation."""`**

![vague docstring](screenshots/03_client_vague_docstring.png)

If I were an LLM and a user asked "What kind of iris is this?", I probably would **not** know to call this tool. The name `classify_iris` gives a hint, but "Does a calculation" says nothing about flowers, species, units (centimeters) or what comes back, so a model choosing among many tools would likely skip it or guess. The tool still works when it's called (it still returned virginica), so the docstring isn't for the code at all. **The docstring is really written for the LLM.** It works like a prompt, and it decides whether the tool gets used.

(I put the original docstring back afterward.)

## Part 6: Add a second tool

I added a `POST /probabilities` endpoint to `api.py` that returns `model.predict_proba()` for each species, plus a matching `iris_probabilities` MCP tool. Its docstring tells the model when to use it instead of `classify_iris`.

![probabilities in /docs](screenshots/04_docs_probabilities.png)

Calling `iris_probabilities` from `client.py` with 6.0, 2.7, 5.1, 1.6:

![client with two tools](screenshots/05_client_probabilities.png)

**How sure is the model?** Not very: **versicolor 68%, virginica 32%, setosa 0%**. Those measurements sit on the border between versicolor and virginica, so `classify_iris` would just say "versicolor" and hide that roughly a third of the trees in the random forest voted virginica. This is exactly the case the new tool is for.

## Part 7: Reflect

**Does our team's prototype need an MCP server?**

No. Primer ("Duolingo for news") is a single app where our own code calls Gemini and our own functions directly. We control both sides, so an ordinary function call or a REST endpoint is simpler, and MCP would add a server process and a protocol layer with no benefit. To become a yes, Primer would have to expose its capabilities to AI apps we *don't* control. For example, it could let users ask Claude Desktop or ChatGPT to "quiz me on today's economy news" using Primer's lessons and progress data. Another case: if Primer turned into an agent choosing among many tools from different services, MCP would give it one standard way to discover and call them.
