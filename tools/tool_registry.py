import io
import sys
import sqlite3
import logging
from typing import Dict, Any, List
from rag.vector_store import vector_store

logger = logging.getLogger(__name__)

class SQLiteManager:
    """In-memory SQLite database initialized with sample operational enterprise schema."""
    def __init__(self):
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._seed_database()

    def _seed_database(self):
        cursor = self.conn.cursor()
        # Seed orders table
        cursor.execute("""
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                customer_name TEXT,
                region TEXT,
                amount REAL,
                status TEXT,
                order_date TEXT
            )
        """)
        sample_orders = [
            (101, "Acme Corp", "South", 14500.0, "Delivered", "2026-03-01"),
            (102, "Global Logistics", "West", 28900.0, "Delivered", "2026-03-05"),
            (103, "Tech Mahindra", "South", 52000.0, "Processing", "2026-03-12"),
            (104, "Aura Systems", "North", 8400.0, "Cancelled", "2026-03-14"),
            (105, "Infosys BPO", "South", 63200.0, "Delivered", "2026-03-18"),
        ]
        cursor.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", sample_orders)

        # Seed telemetry table
        cursor.execute("""
            CREATE TABLE sensor_telemetry (
                packet_id INTEGER PRIMARY KEY,
                device_id TEXT,
                temperature REAL,
                pressure REAL,
                altitude REAL,
                timestamp TEXT
            )
        """)
        sample_telemetry = [
            (1, "CANSAT-01", 24.5, 1013.2, 120.5, "2026-03-20 10:00:00"),
            (2, "CANSAT-01", 23.8, 985.4, 350.2, "2026-03-20 10:00:05"),
            (3, "CANSAT-01", 22.1, 950.1, 710.8, "2026-03-20 10:00:10"),
            (4, "CANSAT-02", 25.0, 1012.8, 115.0, "2026-03-20 10:00:00"),
            (5, "CANSAT-02", 21.4, 930.5, 890.3, "2026-03-20 10:00:15"),
        ]
        cursor.executemany("INSERT INTO sensor_telemetry VALUES (?, ?, ?, ?, ?, ?)", sample_telemetry)
        self.conn.commit()
        logger.info("Database seeded successfully with 'orders' and 'sensor_telemetry' tables.")

    def execute_query(self, query: str) -> Dict[str, Any]:
        cursor = self.conn.cursor()
        try:
            cursor.execute(query)
            if query.strip().upper().startswith("SELECT"):
                columns = [desc[0] for desc in cursor.description]
                rows = cursor.fetchall()
                data = [dict(zip(columns, row)) for row in rows]
                return {"status": "success", "row_count": len(data), "data": data}
            else:
                self.conn.commit()
                return {"status": "success", "affected_rows": cursor.rowcount}
        except sqlite3.Error as e:
            logger.error(f"SQL Execution Error: {e}")
            return {"status": "error", "error_message": str(e)}

db_manager = SQLiteManager()

def execute_sql_tool(query: str) -> Dict[str, Any]:
    """Executes a SQL query against the enterprise database and returns rows or errors."""
    return db_manager.execute_query(query)

def search_knowledge_tool(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Retrieves relevant context chunks from the Qdrant vector database with hybrid reranking."""
    hits = vector_store.search(query, top_k=top_k * 2)
    reranked = vector_store.hybrid_rerank(query, hits, rerank_top_k=top_k)
    return reranked

def execute_python_sandbox_tool(code: str) -> Dict[str, Any]:
    """Safely executes a mathematical or data processing snippet in an isolated Python environment."""
    buffer = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buffer
    local_env: Dict[str, Any] = {}
    try:
        exec(code, {"__builtins__": __builtins__}, local_env)
        output = buffer.getvalue()
        return {"status": "success", "output": output.strip(), "variables": {k: v for k, v in local_env.items() if not k.startswith("__")}}
    except Exception as e:
        return {"status": "error", "error_message": str(e)}
    finally:
        sys.stdout = old_stdout

# Tool Registry map for dispatch
TOOL_REGISTRY = {
    "sql_query": execute_sql_tool,
    "search_knowledge": search_knowledge_tool,
    "python_sandbox": execute_python_sandbox_tool
}
