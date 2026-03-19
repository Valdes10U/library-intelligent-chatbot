# Library Intelligent Chatbot

Academic project focused on intelligent information retrieval for library services.

This repository contains a conversational chatbot (Booky) that supports queries about books, recommendations, rental flow, and library information through an intent-based LSTM model and a FastAPI backend.

## Demo (Example Conversation)

The following is a sample interaction after starting the API and frontend locally:

```text
User: hola
Booky: Es un gusto verte en la biblioteca! ¿En que te puedo ayudar?

User: quiero buscar un libro por autor
Booky: Genial, dime el autor que quieres buscar

User: j.k. rowling
Booky: Libros que te encontramos del autor que mencionaste: ...
```

This transcript is illustrative and based on the current intent-routing logic in the academic prototype.

## Why This Project Matters

This project demonstrates practical skills relevant to data science and applied ML roles:
- Natural language preprocessing and intent classification
- Applied sequence modeling for conversational routing
- Data-driven retrieval over a structured catalog
- API integration for product-style deployment
- End-to-end prototype delivery with backend + frontend

## What The Chatbot Can Do

The chatbot supports user requests such as:
- Search books by author, title, ISBN, or genre
- Recommend books by author, genre, popularity, or language
- Consult library schedules
- Start a rental flow based on catalog availability
- Provide basic facility help (e.g., sections and restroom location)

## Project Structure

```text
.
├── src/
│   ├── backend/
│   │   ├── app.py
│   │   ├── chatbot_engine.py
│   │   ├── data/
│   │   │   ├── books_catalog.csv
│   │   │   └── intents_level1.json
│   │   └── models/
│   │       ├── lstm_model.pkl
│   │       └── tokenizer.pkl
│   └── frontend/
│       ├── index.html
│       ├── assets/
│       ├── scripts/
│       ├── styles/
│       └── Libros/ (ignored in Git)
├── docs/
│   └── academic_report.pdf
├── notebooks/
├── tests/
├── requirements.txt
└── README.md
```

## Stack

- Python
- FastAPI
- TensorFlow / Keras Preprocessing
- NumPy
- Pandas
- HTML/CSS/JavaScript frontend

## Run Locally

### 1. Clone repository

```bash
git clone https://github.com/Valdes10U/library-intelligent-chatbot.git
cd library-intelligent-chatbot
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start backend API

```bash
uvicorn src.backend.app:app --reload
```

Backend will run at:
- http://127.0.0.1:8000

### 5. Open frontend

Open `src/frontend/index.html` with a local static server (recommended):

```bash
python3 -m http.server 5500 --directory src/frontend
```

Then open:
- http://127.0.0.1:5500

Note: The API CORS configuration in `src/backend/app.py` currently allows `http://127.0.0.1:5500`.

## API Usage

Current API endpoint:
- `GET /?message=<text>`

Example:

```bash
curl "http://127.0.0.1:8000/?message=hola"
```

## Testing

A basic smoke test script is included to validate that the API responds and returns JSON with a `message` key.

Run it while the API is running:

```bash
python3 tests/smoke_test_api.py
```

## Data and Model Notes

- Intent patterns are stored in `src/backend/data/intents_level1.json`.
- Book metadata is stored in `src/backend/data/books_catalog.csv`.
- Trained artifacts are stored as pickle files in `src/backend/models/`.

## Repository Scope and Honesty Notes

- This is an academic prototype, not a production system.
- The objective is to demonstrate model integration and retrieval workflow, not state-of-the-art conversational performance.
- Full book PDFs are intentionally excluded from version control for copyright and portfolio safety.

## Limitations

- Uses a single-level intent model and rule-based state transitions.
- No automated test suite implemented yet.
- Rental updates are in-memory during runtime.

## Future Improvements

- Add automated tests for intent routing and API behavior
- Separate business logic into smaller service modules
- Add confidence thresholds and fallback analytics
- Add Docker support for reproducible deployment
- Add model training notebook and experiment tracking summary

## Contributing

Lightweight contribution guidelines are available in `CONTRIBUTING.md`.

## License

This project is distributed under the MIT License. See `LICENSE`.

## Author

- Santiago Valdes Uriarte
