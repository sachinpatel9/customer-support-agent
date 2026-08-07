"""
Local (non-Colab) runner for the MCP customer-management server defined in
mcp_customer_demo.ipynb (cells 5, 7, 9). Logic is unmodified from the notebook;
only DB_PATH and the startup wrapper (no ngrok / no google.colab.userdata) differ.
"""

import sqlite3
import json
import os
from typing import Optional, Dict, Any

from flask import Flask, request, Response, jsonify
from flask_cors import CORS

# ---------------------------------------------------------------------------
# Cell 5: Database setup
# ---------------------------------------------------------------------------

DB_PATH = os.path.join(os.path.dirname(__file__), 'customers.db')


def init_database():
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print("Removed existing database")

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT,
            phone TEXT,
            status TEXT DEFAULT 'active' CHECK(status IN ('active', 'disabled')),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_customer_status ON customers(status)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_customer_email ON customers(email)')

    sample_customers = [
        ('Alice Johnson', 'alice.johnson@email.com', '+1-555-0101', 'active'),
        ('Bob Smith', 'bob.smith@email.com', '+1-555-0102', 'active'),
        ('Carol White', 'carol.white@email.com', '+1-555-0103', 'active'),
        ('David Brown', 'david.brown@email.com', '+1-555-0104', 'disabled'),
        ('Eve Davis', 'eve.davis@email.com', '+1-555-0105', 'active'),
        ('Frank Miller', 'frank.miller@email.com', '+1-555-0106', 'active'),
        ('Grace Wilson', 'grace.wilson@email.com', '+1-555-0107', 'active'),
        ('Henry Moore', 'henry.moore@email.com', '+1-555-0108', 'disabled'),
        ('Iris Taylor', 'iris.taylor@email.com', '+1-555-0109', 'active'),
        ('Jack Anderson', 'jack.anderson@email.com', '+1-555-0110', 'active'),
    ]
    cursor.executemany('''
        INSERT INTO customers (name, email, phone, status)
        VALUES (?, ?, ?, ?)
    ''', sample_customers)
    conn.commit()

    cursor.execute('SELECT COUNT(*) FROM customers')
    count = cursor.fetchone()[0]
    conn.close()
    print(f"Database initialized with {count} customers at {DB_PATH}")


# ---------------------------------------------------------------------------
# Cell 7: CRUD functions
# ---------------------------------------------------------------------------

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {key: row[key] for key in row.keys()}


def get_customer(customer_id: int) -> Dict[str, Any]:
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM customers WHERE id = ?', (customer_id,))
        row = cursor.fetchone()
        conn.close()
        if row:
            return {'success': True, 'customer': row_to_dict(row)}
        return {'success': False, 'error': f'Customer with ID {customer_id} not found'}
    except Exception as e:
        return {'success': False, 'error': f'Database error: {str(e)}'}


def list_customers(status: Optional[str] = None) -> Dict[str, Any]:
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        if status:
            if status not in ['active', 'disabled']:
                return {'success': False, 'error': 'Status must be "active" or "disabled"'}
            cursor.execute('SELECT * FROM customers WHERE status = ? ORDER BY name', (status,))
        else:
            cursor.execute('SELECT * FROM customers ORDER BY name')
        rows = cursor.fetchall()
        conn.close()
        customers = [row_to_dict(row) for row in rows]
        return {'success': True, 'count': len(customers), 'customers': customers}
    except Exception as e:
        return {'success': False, 'error': f'Database error: {str(e)}'}


def add_customer(name: str, email: Optional[str] = None, phone: Optional[str] = None) -> Dict[str, Any]:
    try:
        if not name or not name.strip():
            return {'success': False, 'error': 'Customer name is required'}
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO customers (name, email, phone, status)
            VALUES (?, ?, ?, 'active')
        ''', (name.strip(), email, phone))
        customer_id = cursor.lastrowid
        conn.commit()
        cursor.execute('SELECT * FROM customers WHERE id = ?', (customer_id,))
        row = cursor.fetchone()
        conn.close()
        return {'success': True, 'message': f'Customer created with ID {customer_id}', 'customer': row_to_dict(row)}
    except Exception as e:
        return {'success': False, 'error': f'Database error: {str(e)}'}


def update_customer(customer_id: int, name: Optional[str] = None,
                     email: Optional[str] = None, phone: Optional[str] = None) -> Dict[str, Any]:
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM customers WHERE id = ?', (customer_id,))
        if not cursor.fetchone():
            conn.close()
            return {'success': False, 'error': f'Customer with ID {customer_id} not found'}

        updates, params = [], []
        if name is not None:
            updates.append('name = ?'); params.append(name.strip())
        if email is not None:
            updates.append('email = ?'); params.append(email)
        if phone is not None:
            updates.append('phone = ?'); params.append(phone)
        if not updates:
            conn.close()
            return {'success': False, 'error': 'No fields to update'}

        updates.append('updated_at = CURRENT_TIMESTAMP')
        params.append(customer_id)
        query = f"UPDATE customers SET {', '.join(updates)} WHERE id = ?"
        cursor.execute(query, params)
        conn.commit()
        cursor.execute('SELECT * FROM customers WHERE id = ?', (customer_id,))
        row = cursor.fetchone()
        conn.close()
        return {'success': True, 'message': f'Customer {customer_id} updated successfully', 'customer': row_to_dict(row)}
    except Exception as e:
        return {'success': False, 'error': f'Database error: {str(e)}'}


def disable_customer(customer_id: int) -> Dict[str, Any]:
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM customers WHERE id = ?', (customer_id,))
        if not cursor.fetchone():
            conn.close()
            return {'success': False, 'error': f'Customer with ID {customer_id} not found'}
        cursor.execute('''
            UPDATE customers SET status = 'disabled', updated_at = CURRENT_TIMESTAMP WHERE id = ?
        ''', (customer_id,))
        conn.commit()
        cursor.execute('SELECT * FROM customers WHERE id = ?', (customer_id,))
        row = cursor.fetchone()
        conn.close()
        return {'success': True, 'message': f'Customer {customer_id} has been disabled', 'customer': row_to_dict(row)}
    except Exception as e:
        return {'success': False, 'error': f'Database error: {str(e)}'}


def activate_customer(customer_id: int) -> Dict[str, Any]:
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM customers WHERE id = ?', (customer_id,))
        if not cursor.fetchone():
            conn.close()
            return {'success': False, 'error': f'Customer with ID {customer_id} not found'}
        cursor.execute('''
            UPDATE customers SET status = 'active', updated_at = CURRENT_TIMESTAMP WHERE id = ?
        ''', (customer_id,))
        conn.commit()
        cursor.execute('SELECT * FROM customers WHERE id = ?', (customer_id,))
        row = cursor.fetchone()
        conn.close()
        return {'success': True, 'message': f'Customer {customer_id} has been activated', 'customer': row_to_dict(row)}
    except Exception as e:
        return {'success': False, 'error': f'Database error: {str(e)}'}


# ---------------------------------------------------------------------------
# Cell 9: MCP server (Flask)
# ---------------------------------------------------------------------------

app = Flask(__name__)
CORS(app)

MCP_TOOLS = [
    {
        "name": "get_customer",
        "description": "Retrieve a specific customer by their ID. Returns customer details including name, email, phone, and status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "integer", "description": "The unique ID of the customer to retrieve"}
            },
            "required": ["customer_id"]
        }
    },
    {
        "name": "list_customers",
        "description": "List all customers in the database. Can optionally filter by status (active or disabled).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["active", "disabled"], "description": "Optional filter by customer status"}
            }
        }
    },
    {
        "name": "add_customer",
        "description": "Add a new customer to the database. Name is required, email and phone are optional.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Customer's full name (required)"},
                "email": {"type": "string", "description": "Customer's email address (optional)"},
                "phone": {"type": "string", "description": "Customer's phone number (optional)"}
            },
            "required": ["name"]
        }
    },
    {
        "name": "update_customer",
        "description": "Update an existing customer's information. Provide the customer ID and the fields to update.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "integer", "description": "The unique ID of the customer to update"},
                "name": {"type": "string", "description": "New name (optional)"},
                "email": {"type": "string", "description": "New email (optional)"},
                "phone": {"type": "string", "description": "New phone (optional)"}
            },
            "required": ["customer_id"]
        }
    },
    {
        "name": "disable_customer",
        "description": "Disable a customer account by setting their status to 'disabled'.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "integer", "description": "The unique ID of the customer to disable"}
            },
            "required": ["customer_id"]
        }
    },
    {
        "name": "activate_customer",
        "description": "Activate a customer account by setting their status to 'active'.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "integer", "description": "The unique ID of the customer to activate"}
            },
            "required": ["customer_id"]
        }
    }
]


def create_sse_message(data: Dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"


def handle_initialize(message: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": message.get("id"),
        "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "customer-management-server", "version": "1.0.0"}
        }
    }


def handle_tools_list(message: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": message.get("id"), "result": {"tools": MCP_TOOLS}}


def handle_tools_call(message: Dict[str, Any]) -> Dict[str, Any]:
    params = message.get("params", {})
    tool_name = params.get("name")
    arguments = params.get("arguments", {})

    tool_functions = {
        "get_customer": get_customer,
        "list_customers": list_customers,
        "add_customer": add_customer,
        "update_customer": update_customer,
        "disable_customer": disable_customer,
        "activate_customer": activate_customer,
    }

    if tool_name not in tool_functions:
        return {"jsonrpc": "2.0", "id": message.get("id"),
                "error": {"code": -32601, "message": f"Tool not found: {tool_name}"}}

    try:
        result = tool_functions[tool_name](**arguments)
        return {
            "jsonrpc": "2.0",
            "id": message.get("id"),
            "result": {"content": [{"type": "text", "text": json.dumps(result, indent=2)}]}
        }
    except Exception as e:
        return {"jsonrpc": "2.0", "id": message.get("id"),
                "error": {"code": -32603, "message": f"Tool execution error: {str(e)}"}}


def process_mcp_message(message: Dict[str, Any]) -> Dict[str, Any]:
    method = message.get("method")
    if method == "initialize":
        return handle_initialize(message)
    elif method == "tools/list":
        return handle_tools_list(message)
    elif method == "tools/call":
        return handle_tools_call(message)
    else:
        return {"jsonrpc": "2.0", "id": message.get("id"),
                "error": {"code": -32601, "message": f"Method not found: {method}"}}


@app.route('/mcp', methods=['POST'])
def mcp_endpoint():
    message = request.get_json()

    def generate():
        try:
            print(f"Received MCP message: {message.get('method')}")
            response = process_mcp_message(message)
            print("Sending MCP response")
            yield create_sse_message(response)
        except Exception as e:
            error_response = {"jsonrpc": "2.0", "id": None,
                               "error": {"code": -32700, "message": f"Parse error: {str(e)}"}}
            yield create_sse_message(error_response)

    return Response(generate(), mimetype='text/event-stream')


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy", "server": "customer-management-mcp-server", "version": "1.0.0"})


if __name__ == '__main__':
    init_database()
    # Default port is 5001, not 5000: on macOS, AirPlay Receiver binds 5000 by default.
    port = int(os.environ.get('MCP_PORT', 5001))
    print(f"Starting MCP server on http://127.0.0.1:{port} (MCP endpoint: /mcp)")
    app.run(host='127.0.0.1', port=port, debug=False, use_reloader=False)
