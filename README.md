# FactShield AI

Paste a paragraph and FactShield splits it into separate claims, researches each one on the web, and returns a verdict **with sources**. Ordinary code, not the AI, checks that every cited link really came from a search.

![Start screen with four well-known myths loaded as the example text](docs/start.png)

*The start screen with the built-in example. A Gemini API key is needed to run a check.*

## How it works

```mermaid
flowchart TD
    A[Your text] --> B[Split into claims<br/>up to 8]
    B --> C[Research each claim<br/>DuckDuckGo search]
    C --> D[Judge each claim<br/>verified, false,<br/>misleading or unverified]
    D --> E[Source check<br/>plain code, no AI]
    E --> F[Report and<br/>summary]
```

### The source check

AI models sometimes invent links. After each verdict, the code:

1. removes any link that no search returned
2. changes the verdict to **unverified** when the evidence is too thin
3. writes a note for every change it makes

| Verdict | Evidence it needs |
|---|---|
| Verified | At least 2 real sources from 2 different websites |
| False or misleading | At least 1 real source |
| Anything, with no search done | Always becomes unverified |

## Run it

You need Python 3.10 or newer and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/sathwikguntakala/FactShield-AI.git
cd FactShield-AI
python -m venv .venv
.venv\Scripts\activate          # Windows; on Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Create a file named `.env` in the project folder:

```
GEMINI_API_KEY=your_key_here
```

Then start the app:

```bash
streamlit run app/ui.py
```

Or check one claim in the terminal:

```bash
python -m src.agent_workflow "The Great Wall of China is visible from space."
```

### Optional settings

Add these to `.env` to change them:

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_MODEL` | `gemini-3.6-flash` | Gemini model to use |
| `MAX_CLAIMS` | `8` | Most claims to check |
| `MAX_PARALLEL` | `2` | Claims researched at the same time |
| `SEARCH_BUDGET_PER_CLAIM` | `6` | Most searches per claim |

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

60 tests run without a key or the internet. Two more test the real API when `GEMINI_API_KEY` is set.

## Project layout

```
app/ui.py                  web app
src/agent_workflow.py      the steps, and the source check
src/schemas.py             data types
src/tools/search_tool.py   DuckDuckGo search
tests/                     test suite
```

## Limits

- It reads search result snippets, not whole pages, so it can miss context.
- A real link does not prove that the source supports the claim. Open the sources before you rely on a verdict.
- Results depend on what DuckDuckGo returns, and it may limit many searches in a short time.

## If something goes wrong

| Problem | Try this |
|---|---|
| "API Key: not set" | Check that `.env` is in the project folder, then restart the app |
| Model unavailable | Set `GEMINI_MODEL` to a model your key can use |
| No search results | Wait a few minutes, then try again |

## Author

Made by **Sathwik Guntakala**. [GitHub](https://github.com/sathwikguntakala) · [LinkedIn](https://www.linkedin.com/in/sathwik-guntakala-226213411) · [Portfolio](https://sathwik-guntakala.netlify.app/)

## License

MIT
