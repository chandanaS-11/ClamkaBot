import unittest

import pandas as pd

from nlp_processor import (
    build_count_sql,
    build_llm_prompt,
    build_simple_aggregate_sql,
    detect_intents,
    preprocess_question,
)
from safety import _apply_result_limit, execute_on_sqlite, is_safe


class NlpProcessorTests(unittest.TestCase):
    def setUp(self):
        self.columns = ["Age", "Salary", "Employee", "Department"]

    def test_preprocessing_preserves_question_words_and_punctuation(self):
        average = preprocess_question(
            "What is the average salary?", self.columns, "employees"
        )
        count = preprocess_question(
            "How many employees are there?", self.columns, "employees"
        )

        self.assertEqual(average["corrected"], "What is the average Salary?")
        self.assertEqual(count["corrected"], "How many employees are there?")
        self.assertEqual(count["intent"], "count")

    def test_intent_detection_keeps_aggregate_and_modifiers(self):
        self.assertEqual(
            detect_intents("What is the average salary by department?"),
            ["average", "group"],
        )
        self.assertEqual(
            detect_intents("Show average salary by job title"),
            ["average", "group", "select"],
        )
        self.assertEqual(
            detect_intents("Show employees who joined after 2020"),
            ["filter", "select"],
        )
        self.assertEqual(detect_intents("What is the total number of employees?"), ["count"])
        self.assertEqual(
            detect_intents("Show employees with salary over 50000 ordered by salary"),
            ["filter", "sort", "select"],
        )

    def test_count_sql_uses_actual_table_name(self):
        sql = build_count_sql("employee data")
        self.assertEqual(
            sql, 'SELECT COUNT(*) AS row_count FROM "employee data"'
        )
        prompt = build_llm_prompt(
            "Average salary by department",
            "employee data",
            self.columns,
            "average",
        )
        self.assertIn("TABLE: employee data", prompt)
        self.assertIn("COLUMNS: Age, Salary, Employee, Department", prompt)
        self.assertIn("INTENTS: average, group", prompt)

    def test_simple_aggregate_sql_uses_exact_schema_names(self):
        examples = [
            ("What is the average salary?", ["average"], "AVG"),
            ("What is the total salary?", ["sum"], "SUM"),
            ("What is the highest salary?", ["max"], "MAX"),
            ("What is the lowest salary?", ["min"], "MIN"),
        ]
        for question, intents, function in examples:
            with self.subTest(question=question):
                sql = build_simple_aggregate_sql(
                    question, "Employees", self.columns, intents
                )
                self.assertIn(f'{function}("Salary")', sql)
                self.assertIn('FROM "Employees"', sql)
                self.assertNotIn("LIMIT", sql.upper())


class SqlSafetyAndExecutionTests(unittest.TestCase):
    def test_aggregate_queries_do_not_receive_implicit_limit(self):
        self.assertEqual(
            _apply_result_limit("SELECT COUNT(*) FROM employees"),
            "SELECT COUNT(*) FROM employees",
        )
        self.assertEqual(
            _apply_result_limit("SELECT * FROM employees"),
            "SELECT * FROM employees LIMIT 1000",
        )

    def test_count_query_executes_against_dataframe(self):
        frame = pd.DataFrame({"Employee": ["A", "B", "C"]})
        rows, columns, elapsed_ms = execute_on_sqlite(
            build_count_sql("employees"), frame, "employees"
        )

        self.assertEqual(columns, ["row_count"])
        self.assertEqual(rows, [{"row_count": 3}])
        self.assertGreaterEqual(elapsed_ms, 0)

    def test_existing_aggregate_queries_execute_correctly(self):
        frame = pd.DataFrame({"Salary": [100, 200]})
        examples = [
            ("What is the average salary?", ["average"], 150),
            ("What is the total salary?", ["sum"], 300),
            ("What is the highest salary?", ["max"], 200),
            ("What is the lowest salary?", ["min"], 100),
        ]
        for question, intents, expected in examples:
            with self.subTest(question=question):
                sql = build_simple_aggregate_sql(
                    question, "employees", list(frame.columns), intents
                )
                rows, _, _ = execute_on_sqlite(sql, frame, "employees")
                self.assertEqual(list(rows[0].values()), [expected])

    def test_existing_sql_safety_checks_still_block_mutations(self):
        self.assertEqual(is_safe("SELECT * FROM employees")[0], True)
        self.assertEqual(is_safe("DELETE FROM employees")[0], False)
        self.assertEqual(
            is_safe("SELECT * FROM employees; DROP TABLE employees")[0], False
        )


if __name__ == "__main__":
    unittest.main()
