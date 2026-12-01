# backend/nlp_processor.py — Enhanced NLP pre-processing layer
# Handles: typos, singular/plural, synonyms, fuzzy column matching
# Pure Python: regex, difflib, rule-based — runs in <1ms

import re
from difflib import get_close_matches

# ── Intent patterns ──
INTENT_PATTERNS = {
    "count": [
        r"\bhow many\b", r"\bcount\b", r"\btotal number\b", r"\bnumber of\b",
        r"\btotal\s+(?:employees?|staff|people|customers?|products?|rows?|records?)\b",
    ],
    "sum": [r"\btotal\b", r"\bsum\b", r"\baggregate\b"],
    "average": [r"\baverage\b", r"\bavg\b", r"\bmean\b"],
    "max": [r"\bmax\b", r"\bmaximum\b", r"\bhighest\b", r"\blargest\b", r"\btop\b", r"\bbiggest\b"],
    "min": [r"\bmin\b", r"\bminimum\b", r"\blowest\b", r"\bsmallest\b", r"\bbottom\b"],
    "group": [r"\bgroup(?:ed)?\s+by\b", r"\bby\s+(?:department|category|team|region|month|year)\b", r"\bper\b", r"\beach\b"],
    "filter": [
        r"\bwhere\b", r"\bfilter\b", r"\bonly\b", r"\bwith\b", r"\bwhose\b",
        r"\bgreater than\b", r"\bless than\b", r"\bat least\b", r"\bat most\b",
        r"\bafter\b", r"\bbefore\b", r"\bbetween\b", r"\bover\b", r"\bunder\b",
        r"\babove\b", r"\bbelow\b",
    ],
    "sort": [r"\bsort(?:ed)?\b", r"\border(?:ed)?\s+by\b", r"\brank\b", r"\btop \d+\b", r"\bbottom \d+\b"],
    "select": [r"\bshow\b", r"\blist\b", r"\bget\b", r"\bdisplay\b", r"\bfind\b", r"\bfetch\b"],
    "mutation": [
        r"\binsert\b", r"\bdelete\b", r"\bdrop\b", r"\btruncate\b", r"\bupdate\b",
        r"\bcreate table\b", r"\bcreate\b", r"\balter\b", r"\brollback\b", r"\bcommit\b",
        r"\bbegin\b", r"\breplace\b"
    ],
}

# ── Typo corrections ──
CORRECTIONS = {
    "employes": "employees", "emploee": "employee", "emploeyee": "employee",
    "deprtment": "department", "dept": "department",
    "salry": "salary", "sal": "salary",
    "prodct": "product", "custmer": "customer",
    "revnue": "revenue", "totl": "total",
    "avrage": "average", "maximm": "maximum", "minimm": "minimum",
    "recrd": "record", "recrds": "records",
    "categry": "category", "categores": "categories",
}

# ── Synonym map for common words ──
SYNONYMS = {
    "sport": ["sports", "sport", "sporting"],
    "sports": ["sports", "sport", "sporting"],
    "employee": ["employees", "employee", "emp", "staff", "worker"],
    "employees": ["employees", "employee", "emp", "staff", "workers"],
    "category": ["categories", "category", "cat", "type"],
    "categories": ["categories", "category", "cat", "types"],
    "product": ["products", "product", "item", "items"],
    "products": ["products", "product", "items"],
    "record": ["records", "record", "entry", "entries", "row", "rows"],
    "records": ["records", "record", "entries", "rows"],
    "department": ["departments", "department", "dept", "depts"],
    "departments": ["departments", "department", "depts"],
    "sale": ["sales", "sale", "transaction"],
    "sales": ["sales", "sale", "transactions"],
    "order": ["orders", "order"],
    "orders": ["orders", "order"],
    "customer": ["customers", "customer", "client", "clients"],
    "customers": ["customers", "customer", "clients"],
}

MEANINGLESS_INPUT_PATTERNS = [
    r"^\s*$",
    r"^(hi|hello|hey|yo|hola|test|ok|okay|thanks|thank you)\W*$",
]

NON_QUERY_SINGLE_TOKENS = {
    "hi", "hello", "hey", "yo", "hola", "test", "ok", "okay",
    "thanks", "thankyou", "hmm", "huh", "lol", "bro", "sup",
}

FUZZY_MATCH_EXCLUDED_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "from", "get", "give", "has", "have", "how", "i", "in", "is", "it",
    "list", "many", "me", "of", "on", "or", "please", "show", "that", "the",
    "their", "there", "these", "this", "to", "was", "were", "what", "when",
    "where", "which", "who", "with", "would", "average", "avg", "mean", "sum",
    "total", "max", "maximum", "highest", "largest", "biggest", "min",
    "minimum", "lowest", "smallest", "count", "top", "bottom", "first", "last",
    "group", "sort", "order", "employee", "employees", "department",
    "departments", "customer", "customers", "product", "products", "category",
    "categories", "salary", "salaries",
}


def simple_stem(word: str) -> str:
    """Very simple stemmer: strips common English suffixes to get root form."""
    w = word.lower()
    # Order matters — check longer suffixes first
    for suffix in ("ies", "ves", "ses", "ches", "shes", "xes"):
        if w.endswith(suffix) and len(w) > len(suffix) + 2:
            if suffix == "ies":
                return w[:-3] + "y"
            return w[:-len(suffix)] + suffix[-2] if suffix.endswith("es") else w[:-len(suffix)]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def normalize_word(word: str, column_names: list = None, table_name: str = "") -> str:
    """
    Normalize a word by:
    1. Checking corrections dict
    2. Checking synonyms
    3. Fuzzy matching against column names and table name
    4. Simple stemming + re-match
    """
    match = re.fullmatch(r"([^\w]*)([\w'-]+)([^\w]*)", word, re.UNICODE)
    if not match:
        return word
    prefix, token, suffix = match.groups()
    lower = token.lower()

    def preserve_punctuation(value: str) -> str:
        return f"{prefix}{value}{suffix}"

    if lower in {
        "average", "avg", "mean", "sum", "total", "max", "maximum", "highest",
        "largest", "biggest", "min", "minimum", "lowest", "smallest", "count",
        "top", "bottom", "first", "last", "group", "sort", "order",
    }:
        return word

    # Direct correction
    if lower in CORRECTIONS:
        return preserve_punctuation(CORRECTIONS[lower])

    if not column_names:
        return word

    # Build target list: column names + table name
    targets = [str(c).lower() for c in column_names]
    if table_name:
        targets.append(table_name.lower())

    # Direct match
    if lower in targets:
        for c in column_names:
            if c.lower() == lower:
                return preserve_punctuation(c)
        if table_name.lower() == lower:
            return preserve_punctuation(table_name)

    if lower in FUZZY_MATCH_EXCLUDED_WORDS:
        return word

    # Synonym expansion — check if any synonym matches a target
    if lower in SYNONYMS:
        for syn in SYNONYMS[lower]:
            if syn in targets:
                # Return the matching target in original case
                for c in column_names:
                    if c.lower() == syn:
                        return preserve_punctuation(c)
                if table_name.lower() == syn:
                    return preserve_punctuation(table_name)
        # Also check stem of synonyms
        for syn in SYNONYMS[lower]:
            for t in targets:
                if simple_stem(syn) == simple_stem(t):
                    for c in column_names:
                        if c.lower() == t:
                            return preserve_punctuation(c)
                    if table_name.lower() == t:
                        return preserve_punctuation(table_name)

    # Stem matching — compare stem of input word to stems of targets
    input_stem = simple_stem(lower)
    for target in targets:
        if simple_stem(target) == input_stem:
            for c in column_names:
                if c.lower() == target:
                    return preserve_punctuation(c)
            if table_name.lower() == target:
                return preserve_punctuation(table_name)

    # Fuzzy match only plausible misspellings; broad matching corrupts ordinary prose.
    if len(lower) < 4:
        return word
    matches = get_close_matches(lower, targets, n=1, cutoff=0.82)
    if matches:
        target = matches[0]
        if abs(len(lower) - len(target)) > max(1, len(lower) // 5):
            return word
        for c in column_names:
            if c.lower() == target:
                return preserve_punctuation(c)
        if table_name.lower() == target:
            return preserve_punctuation(table_name)

    return word


def detect_intents(question: str) -> list:
    """Detect all SQL intents present so modifiers are not lost."""
    q_lower = (question or "").lower()
    matches = {
        intent for intent, patterns in INTENT_PATTERNS.items()
        if any(re.search(pattern, q_lower) for pattern in patterns)
    }

    if "mutation" in matches:
        return ["mutation"]
    if re.search(r"\bin\s+[A-Z][A-Za-z0-9_-]*\b", question or ""):
        matches.add("filter")
    without_ordering = re.sub(
        r"\b(?:order(?:ed)?|sort(?:ed)?)\s+by\b", "", q_lower
    )
    if re.search(r"\bby\s+\w+", without_ordering):
        matches.add("group")
    if "count" in matches and re.search(
        r"\btotal\s+(?:number|employees?|staff|people|customers?|products?|rows?|records?)\b",
        q_lower,
    ):
        matches.discard("sum")

    ordered = ["count", "sum", "average", "max", "min", "group", "filter", "sort", "select"]
    return [intent for intent in ordered if intent in matches] or ["select"]


def detect_intent(question: str) -> str:
    """Return the primary SQL intent, retaining the existing API contract."""
    return detect_intents(question)[0]


def is_meaningless_input(question: str) -> bool:
    """Return True for conversational/noise inputs that are not data questions."""
    text = (question or "").strip().lower()
    for pattern in MEANINGLESS_INPUT_PATTERNS:
        if re.match(pattern, text):
            return True

    if re.match(r"^[a-zA-Z_]+$", text) and text in NON_QUERY_SINGLE_TOKENS:
        return True

    # Nonsense like "asdfgh" or repeated chars should be rejected.
    if re.match(r"^[a-z]{4,}$", text) and len(set(text)) <= 3:
        return True

    return False


def extract_row_scope(question: str) -> tuple:
    """Return (scope_word, n) for phrases like 'top 10', 'first 5', 'last 3'."""
    q = (question or "").lower()
    m = re.search(r"\b(top|first|last)\s+(\d+)\b", q)
    if not m:
        return None, None
    return m.group(1), int(m.group(2))


def _pick_metric_column(question: str, columns: list) -> str:
    """Best-effort metric column selection for SUM/AVG row-scoped queries."""
    q = (question or "").lower()
    lowered_columns = [c.lower() for c in columns]

    # Prefer explicit "sum of <column>" / "average <column>" mention.
    m = re.search(r"\b(?:sum|total|avg|average|mean)\s+(?:of\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\b", q)
    if m:
        token = m.group(1).lower()
        for i, col in enumerate(lowered_columns):
            if token == col:
                return columns[i]

    # Otherwise use first column explicitly mentioned in question.
    for i, col in enumerate(lowered_columns):
        if re.search(rf"\b{re.escape(col)}\b", q):
            return columns[i]

    # Last resort: first column.
    return columns[0] if columns else "*"


def build_row_scoped_agg_sql(question: str, table_name: str, columns: list, intent: str) -> str:
    """Build deterministic SQL for row-scoped SUM/AVG edge cases.

    Example:
    SELECT SUM(salary) AS sum_salary
    FROM (SELECT salary FROM employees ORDER BY salary DESC LIMIT 10)
    """
    if intent not in {"sum", "average"}:
        return ""

    scope, n = extract_row_scope(question)
    if not scope or not n:
        return ""

    metric_col = _pick_metric_column(question, columns)
    agg_fn = "SUM" if intent == "sum" else "AVG"
    alias = f"{intent}_{metric_col}".replace(" ", "_")

    if scope == "top":
        order_clause = f"ORDER BY {metric_col} DESC"
    elif scope == "last":
        order_clause = f"ORDER BY rowid DESC"
    else:  # first
        order_clause = f"ORDER BY rowid ASC"

    return (
        f"SELECT {agg_fn}({metric_col}) AS {alias} "
        f"FROM (SELECT {metric_col} FROM {table_name} {order_clause} LIMIT {n})"
    )


def build_mutation_syntax_template(question: str, table_name: str, columns: list) -> str:
    """Return non-executable mutation SQL syntax templates for destructive intents."""
    q = (question or "").lower()
    sample_cols = ", ".join(columns[:2]) if columns else "column1, column2"
    sample_vals = ", ".join(["value1", "value2"][: max(1, min(2, len(columns)))])

    if "insert" in q:
        return f"INSERT INTO {table_name} ({sample_cols}) VALUES ({sample_vals})"
    if "delete" in q:
        return f"DELETE FROM {table_name} WHERE condition"
    if "drop" in q:
        return f"DROP TABLE {table_name}"
    if "update" in q:
        first_col = columns[0] if columns else "column1"
        return f"UPDATE {table_name} SET {first_col} = value WHERE condition"
    if "alter" in q:
        return f"ALTER TABLE {table_name} ADD COLUMN new_column TEXT"
    if "create table" in q or re.search(r"\bcreate\b", q):
        return "CREATE TABLE table_name (column1 TEXT, column2 INTEGER)"
    if "truncate" in q:
        return f"DELETE FROM {table_name}"
    if "rollback" in q:
        return "ROLLBACK"
    if "commit" in q:
        return "COMMIT"
    if "begin" in q:
        return "BEGIN TRANSACTION"

    return "ALTER TABLE table_name -- mutation syntax"


def preprocess_question(question: str, column_names: list = None, table_name: str = "") -> dict:
    """
    Full NLP pre-processing pipeline:
    1. Clean & normalize
    2. Correct typos + normalize words (stem, synonym, fuzzy)
    3. Detect intent
    Returns dict with processed info for the LLM prompt.
    """
    cleaned = (question or "").strip()
    cleaned = re.sub(r'\s+', ' ', cleaned)

    # Normalize each word
    words = cleaned.split()
    corrected_words = [normalize_word(w, column_names, table_name) for w in words]
    corrected = " ".join(corrected_words)

    intents = detect_intents(corrected)
    intent = intents[0]
    meaningless = is_meaningless_input(corrected)

    return {
        "original": question,
        "corrected": corrected,
        "intent": intent,
        "intents": intents,
        "is_meaningless": meaningless,
        "is_mutation_intent": intent == "mutation",
        "had_typos": corrected != cleaned,
    }

def build_count_sql(table_name: str) -> str:
    """Build a safe, deterministic row count using the actual table name."""
    return f"SELECT COUNT(*) AS row_count FROM {_quote_identifier(table_name)}"


def _quote_identifier(identifier: str) -> str:
    return '"' + str(identifier).replace('"', '""') + '"'


def build_simple_aggregate_sql(question: str, table_name: str, columns: list,
                               intents: list) -> str:
    """Build simple single-column aggregates without relying on model output."""
    aggregate_functions = {
        "sum": "SUM",
        "average": "AVG",
        "max": "MAX",
        "min": "MIN",
    }
    aggregate_intent = next(
        (name for name in aggregate_functions if name in intents), None
    )
    if not aggregate_intent or any(
        modifier in intents for modifier in ("group", "filter", "sort")
    ):
        return ""

    q_lower = (question or "").lower()
    metric = next(
        (
            column for column in columns
            if re.search(rf"(?<!\w){re.escape(str(column).lower())}(?!\w)", q_lower)
        ),
        None,
    )
    if metric is None:
        return ""

    alias = re.sub(r"\W+", "_", f"{aggregate_intent}_{metric}").strip("_").lower()
    return (
        f"SELECT {aggregate_functions[aggregate_intent]}({_quote_identifier(metric)}) "
        f'AS "{alias}" FROM {_quote_identifier(table_name)}'
    )


def build_llm_prompt(question: str, table_name: str, columns: list, intent: str) -> str:
    col_list = ", ".join(columns)
    intents = ", ".join(detect_intents(question))

    prompt = f"""
You are an expert SQLite SQL query generator.

TABLE: {table_name}
COLUMNS: {col_list}
INTENT: {intent}
INTENTS: {intents}
QUESTION: {question}

STRICT RULES:

1. Generate only a valid SQLite SELECT query.
2. Use only the exact given table and column names, preserving spelling and capitalization.
3. Understand the exact meaning of the question.
4. Use the correct aggregate function:
   - Average or mean -> AVG(column)
   - Total or sum -> SUM(column)
   - Highest or maximum -> MAX(column)
   - Lowest or minimum -> MIN(column)
   - How many or count -> COUNT(*)
5. For average salary, generate AVG(Salary), not SELECT Salary.
6. For highest salary, generate MAX(Salary).
7. For lowest salary, generate MIN(Salary).
8. For total salary, generate SUM(Salary).
9. For grouping questions, use GROUP BY the requested column, even when an aggregate is also requested.
10. For sorting questions, use ORDER BY with ASC or DESC.
11. Use WHERE for filtering conditions; do not confuse ORDER BY with GROUP BY.
12. Never select unrelated columns.
13. Do not add LIMIT to aggregate queries unless the question
    specifically asks to aggregate a limited set of rows.
14. Use LIMIT 100 only for normal detail/list queries.
15. Use the actual table name exactly as listed above.
16. Never generate INSERT, UPDATE, DELETE, DROP or other
    data-changing commands.
17. If the question is meaningless or unrelated to the data,
    output exactly: invalid input.

EXAMPLES:

Question: What is the average salary?
SQL: SELECT AVG(Salary) AS average_salary FROM {table_name};

Question: What is the highest salary?
SQL: SELECT MAX(Salary) AS highest_salary FROM {table_name};

Question: What is the total salary?
SQL: SELECT SUM(Salary) AS total_salary FROM {table_name};

Question: How many employees are there?
SQL: SELECT COUNT(*) AS employee_count FROM {table_name};

Question: Show employees in IT department.
SQL: SELECT * FROM {table_name} WHERE Department LIKE '%IT%' LIMIT 100;

OUTPUT:
Return ONLY the SQL query or exactly invalid input.
No explanation, markdown or backticks.
"""
    return prompt
