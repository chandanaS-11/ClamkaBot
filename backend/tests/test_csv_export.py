import csv
import io
import json
import os
import unittest
from unittest.mock import patch

os.environ["DATABASE_URL"] = "postgresql://test:test@127.0.0.1:5432/test"
os.environ["SECRET_KEY"] = "test-only-secret-for-export-tests"

from fastapi.testclient import TestClient

import main
import pandas as pd


OWNER = "owner@example.test"
OTHER_USER = "other@example.test"


class FakeConnection:
    def close(self):
        pass

    def commit(self):
        pass


class FakeCursor:
    def __init__(self, histories, upload_dates, execution_times):
        self.histories = histories
        self.upload_dates = upload_dates
        self.execution_times = execution_times
        self.result = None
        self.results = []

    def execute(self, query, params=()):
        if "FROM query_history WHERE id=%s AND email=%s" in query:
            history_id, email = params
            history = self.histories.get(history_id)
            self.result = history if history and history["email"] == email else None
        elif "FROM query_history q" in query:
            email = params[0]
            table_name = params[1] if len(params) > 1 else None
            self.results = []
            for history in self.histories.values():
                if history["email"] != email:
                    continue
                if table_name is not None and history["table_name"] != table_name:
                    continue
                row = dict(history)
                row["uploaded_at"] = self.upload_dates.get(
                    (email, history["table_name"])
                )
                row["executed_at"] = self.execution_times.get(history["id"])
                self.results.append(row)
            self.result = None
        elif "SELECT 1 FROM datasets" in query:
            email, table_name = params
            self.result = (
                {"exists": 1}
                if (email, table_name) in self.upload_dates
                else None
            )
        elif "FROM datasets" in query:
            email, table_name = params
            uploaded_at = self.upload_dates.get((email, table_name))
            self.result = {"uploaded_at": uploaded_at} if uploaded_at else None
        elif "FROM execution_log" in query:
            email, history_id = params
            executed_at = self.execution_times.get(history_id)
            self.result = {"executed_at": executed_at} if executed_at else None
        else:
            self.result = None

    def fetchone(self):
        return self.result

    def fetchall(self):
        return self.results


def _history(history_id, question, sql, executed=True, table_name="employee_sample",
             email=OWNER):
    return {
        "id": history_id,
        "email": email,
        "nl_query": question,
        "sql_query": sql,
        "table_name": table_name,
        "intent": "select",
        "executed": executed,
    }


class CsvExportEndpointTests(unittest.TestCase):
    def setUp(self):
        self.histories = {
            101: _history(
                101,
                "Show employee salaries",
                "SELECT Employee, Salary FROM employee_sample ORDER BY Salary DESC",
            ),
            102: _history(
                102,
                "How many employees are there?",
                "SELECT COUNT(*) AS employee_count FROM employee_sample",
            ),
            103: _history(
                103,
                "Show employees with very high salary",
                "SELECT Employee FROM employee_sample WHERE Salary > 999999",
            ),
            104: _history(
                104,
                "List employees",
                "SELECT Employee FROM employee_sample",
                executed=False,
            ),
            105: _history(
                105,
                "Delete employees",
                "DELETE FROM employee_sample",
            ),
            106: _history(
                106,
                "Count employees by department",
                "SELECT Department, COUNT(*) AS department_count "
                "FROM employee_sample GROUP BY Department",
            ),
            107: _history(
                107,
                "Show sales",
                "SELECT Sale FROM sales",
                table_name="sales",
            ),
            108: _history(
                108,
                "List archived items",
                "SELECT Item FROM archived_items",
                table_name="archived_items",
            ),
            201: _history(
                201,
                "Other user's private question",
                "SELECT Employee FROM employee_sample",
                email=OTHER_USER,
            ),
        }
        self.frames = {
            (OWNER, "employee_sample"): pd.DataFrame(
            {
                "Employee": ["Asha", "Ravi", "Mina"],
                "Salary": [42000, 51000, 39000],
                "Department": ["IT", "IT", "HR"],
            }
            ),
            (OWNER, "sales"): pd.DataFrame({"Sale": [8, 9]}),
        }
        self.upload_dates = {
            (OWNER, "employee_sample"): "2025-03-04T10:11:12",
            (OWNER, "sales"): "2025-04-06T09:08:07",
        }
        self.execution_times = {
            history_id: "2025-03-05T14:15:16"
            for history_id in (101, 102, 103, 105, 106, 107, 108)
        }
        self.patches = [
            patch.object(main, "init_db"),
            patch.object(main, "get_db", side_effect=lambda: FakeConnection()),
            patch.object(
                main,
                "get_cursor",
                side_effect=lambda conn: FakeCursor(
                    self.histories, self.upload_dates, self.execution_times
                ),
            ),
            patch.object(
                main,
                "_get_dataset",
                side_effect=lambda email, table_name: self.frames.get(
                    (email, table_name)
                ),
            ),
        ]
        for item in self.patches:
            item.start()

        self.client_context = TestClient(main.app)
        self.client = self.client_context.__enter__()
        self.headers = {"Authorization": f"Bearer {main.create_token(OWNER)}"}

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        for item in reversed(self.patches):
            item.stop()

    def test_csv_contains_selected_question_sql_metadata_and_all_rows(self):
        response = self.client.get("/history/101/export/csv", headers=self.headers)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "text/csv; charset=utf-8")
        self.assertIn("employee_salaries_report.csv", response.headers["content-disposition"])
        rows = list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))
        metadata = {row[0]: row[1] for row in rows if len(row) == 2}

        self.assertEqual(metadata["Question"], "Show employee salaries")
        self.assertEqual(
            metadata["Generated SQL"],
            "SELECT Employee, Salary FROM employee_sample ORDER BY Salary DESC",
        )
        self.assertEqual(metadata["Dataset/Table"], "employee_sample")
        self.assertEqual(metadata["Original Upload Date"], "2025-03-04T10:11:12")
        self.assertEqual(metadata["Query Execution Date"], "2025-03-05T14:15:16")
        self.assertNotIn("How many employees are there?", response.text)
        result_start = rows.index(["Employee", "Salary"])
        self.assertEqual(
            rows[result_start + 1:],
            [["Ravi", "51000"], ["Asha", "42000"], ["Mina", "39000"]],
        )

    def test_csv_for_another_chat_contains_only_its_results(self):
        response = self.client.get("/history/102/export/csv", headers=self.headers)

        self.assertEqual(response.status_code, 200)
        rows = list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))
        metadata = {row[0]: row[1] for row in rows if len(row) == 2}
        self.assertEqual(metadata["Question"], "How many employees are there?")
        result_start = rows.index(["employee_count"])
        self.assertEqual(rows[result_start + 1:], [["3"]])
        self.assertNotIn("Show employee salaries", response.text)

    def test_empty_results_return_a_valid_csv_with_headers(self):
        response = self.client.get("/history/103/export/csv", headers=self.headers)

        self.assertEqual(response.status_code, 200)
        rows = list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))
        self.assertIn(["Employee"], rows)
        self.assertEqual(rows[-1], ["Employee"])

    def test_unexecuted_query_returns_conflict(self):
        response = self.client.get("/history/104/export/csv", headers=self.headers)

        self.assertEqual(response.status_code, 409)
        self.assertIn("Run this query", response.json()["detail"])

    def test_unsafe_stored_query_is_not_exported_or_executed(self):
        response = self.client.get("/history/105/export/csv", headers=self.headers)

        self.assertEqual(response.status_code, 400)
        self.assertIn("not safe to export", response.json()["detail"])

    def test_missing_dataset_returns_not_found(self):
        with patch.object(main, "_get_dataset", return_value=None):
            response = self.client.get("/history/101/export/csv", headers=self.headers)

        self.assertEqual(response.status_code, 404)
        self.assertIn("Dataset is not available", response.json()["detail"])

    def test_authentication_and_query_ownership_are_required(self):
        unauthenticated = self.client.get("/history/101/export/csv")
        other_user = self.client.get(
            "/history/101/export/csv",
            headers={"Authorization": f"Bearer {main.create_token(OTHER_USER)}"},
        )

        self.assertEqual(unauthenticated.status_code, 403)
        self.assertEqual(other_user.status_code, 404)

    def test_export_all_includes_all_owned_queries_and_complete_results(self):
        response = self.client.get(
            "/history/export/all/csv?table_name=employee_sample",
            headers=self.headers,
        )

        self.assertEqual(response.status_code, 200)
        rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
        self.assertEqual([int(row["Query ID"]) for row in rows], [101, 102, 103, 104, 105, 106])
        self.assertNotIn("Other user's private question", response.text)

        employee_query = next(row for row in rows if row["Query ID"] == "101")
        self.assertEqual(employee_query["Original Question"], "Show employee salaries")
        self.assertEqual(
            employee_query["Generated SQL"],
            "SELECT Employee, Salary FROM employee_sample ORDER BY Salary DESC",
        )
        self.assertEqual(employee_query["Dataset Name"], "employee_sample")
        self.assertEqual(
            employee_query["Original CSV Upload Date"], "2025-03-04T10:11:12"
        )
        self.assertEqual(
            employee_query["Query Execution Date and Time"],
            "2025-03-05T14:15:16",
        )
        result_data = json.loads(employee_query["Results JSON"])
        self.assertEqual(result_data["columns"], ["Employee", "Salary"])
        self.assertEqual(
            result_data["rows"],
            [
                {"Employee": "Ravi", "Salary": 51000},
                {"Employee": "Asha", "Salary": 42000},
                {"Employee": "Mina", "Salary": 39000},
            ],
        )
        self.assertEqual(result_data["status"], "ok")

    def test_export_all_preserves_different_result_shapes_and_missing_states(self):
        response = self.client.get(
            "/history/export/all/csv?table_name=employee_sample",
            headers=self.headers,
        )
        rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
        by_id = {int(row["Query ID"]): row for row in rows}

        grouped = json.loads(by_id[106]["Results JSON"])
        self.assertEqual(grouped["columns"], ["Department", "department_count"])
        self.assertEqual(
            grouped["rows"],
            [
                {"Department": "HR", "department_count": 1},
                {"Department": "IT", "department_count": 2},
            ],
        )
        self.assertEqual(
            json.loads(by_id[104]["Results JSON"])["status"],
            "not_executed",
        )
        self.assertEqual(
            json.loads(by_id[105]["Results JSON"])["status"],
            "blocked",
        )
        all_response = self.client.get(
            "/history/export/all/csv", headers=self.headers
        )
        all_rows = list(
            csv.DictReader(io.StringIO(all_response.content.decode("utf-8-sig")))
        )
        missing_cache = next(row for row in all_rows if row["Query ID"] == "108")
        self.assertEqual(
            json.loads(missing_cache["Results JSON"])["status"],
            "dataset_unavailable",
        )

    def test_export_all_filters_by_dataset_and_handles_empty_history(self):
        sales_response = self.client.get(
            "/history/export/all/csv?table_name=sales",
            headers=self.headers,
        )
        sales_rows = list(
            csv.DictReader(io.StringIO(sales_response.content.decode("utf-8-sig")))
        )
        self.assertEqual([row["Query ID"] for row in sales_rows], ["107"])
        self.assertEqual(sales_rows[0]["Original CSV Upload Date"], "2025-04-06T09:08:07")
        sales_results = json.loads(sales_rows[0]["Results JSON"])
        self.assertEqual(sales_results["columns"], ["Sale"])
        self.assertEqual(sales_results["rows"], [{"Sale": 8}, {"Sale": 9}])

        empty_headers = {
            "Authorization": f"Bearer {main.create_token('empty@example.test')}"
        }
        empty_response = self.client.get(
            "/history/export/all/csv", headers=empty_headers
        )
        self.assertEqual(empty_response.status_code, 200)
        empty_rows = list(csv.reader(io.StringIO(empty_response.content.decode("utf-8-sig"))))
        self.assertEqual(len(empty_rows), 1)
        self.assertEqual(empty_rows[0][0], "Query ID")

    def test_export_all_rejects_missing_selected_dataset(self):
        response = self.client.get(
            "/history/export/all/csv?table_name=not_uploaded",
            headers=self.headers,
        )

        self.assertEqual(response.status_code, 404)
        self.assertIn("Dataset not found", response.json()["detail"])

    def test_existing_pdf_and_docx_exports_still_respond(self):
        pdf = self.client.get("/history/101/export/pdf", headers=self.headers)
        docx = self.client.get("/history/101/export/docx", headers=self.headers)

        self.assertEqual(pdf.status_code, 200)
        self.assertEqual(pdf.headers["content-type"], "application/pdf")
        self.assertTrue(pdf.content.startswith(b"%PDF"))
        self.assertEqual(
            docx.status_code,
            200,
        )
        self.assertIn(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            docx.headers["content-type"],
        )
        self.assertTrue(docx.content.startswith(b"PK"))


if __name__ == "__main__":
    unittest.main()
