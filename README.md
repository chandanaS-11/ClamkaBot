# ClamkaBot – AI-Powered Data Analysis Chatbot

ClamkaBot is an AI-powered chatbot that allows users to analyze CSV datasets using natural language. Users can ask questions in plain English and receive SQL queries, results, and downloadable reports.

## Features

- **User Authentication:** Secure user registration and login.
- **CSV Upload:** Upload datasets for analysis.
- **Natural Language Queries:** Ask questions about data using simple English.
- **SQL Generation:** Convert natural language questions into SQL queries.
- **Data Analysis:** Perform operations such as COUNT, SUM, AVG, MIN, and MAX.
- **Chat History:** View and search previous queries.
- **CSV Export:** Download individual query results or export all query history.
- **PDF and DOCX Export:** Download reports in different formats.
- **Dashboard:** Access dataset and query information.

## Technology Stack

**Frontend**
- React.js
- Vite
- JavaScript
- CSS

**Backend**
- Python
- FastAPI
- Pandas
- SQLite

**Database and AI**
- Supabase
- Groq API
- SQL

## Project Structure

```text
ClamkaBot/
│
├── backend/
│   ├── main.py
│   ├── nlp_processor.py
│   ├── mistral_client.py
│   ├── safety.py
│   ├── tests/
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── index.html
│
├── .gitignore
├── render.yaml
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd ClamKaBot-main
```

### 2. Backend Setup

```bash
cd backend
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file inside the backend folder and configure the required environment variables:

```env
SECRET_KEY=your_secret_key
GROQ_API_KEY=your_groq_api_key
```

Add your Supabase database configuration and other required settings.

Start the backend:

```bash
uvicorn main:app --reload
```

Backend URL: `http://127.0.0.1:8000`

API documentation: `http://127.0.0.1:8000/docs`

### 3. Frontend Setup

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```
Local Frontend URL: http://localhost:5174/


Open the local URL displayed by Vite in your browser.

## Testing

Run backend tests from the backend directory:

```bash
python -m unittest discover -s tests -v
```

## Security

- Environment variables are used to store sensitive credentials.
- Authentication is required for protected operations.
- `.env` files and sensitive information should not be uploaded to GitHub.

## Future Enhancements

- Support for more file formats.
- Advanced data visualizations.
- Improved natural language understanding.
- More detailed analytics and reporting.

## License

This project is developed for educational and academic purposes.
