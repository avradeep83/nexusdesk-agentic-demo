"""NexusDesk MCP server.

Exposes workplace tools over the Model Context Protocol (stdio transport).
The Streamlit app spawns this file as a subprocess and calls the tools
below through an MCP client session. State that must survive a call
(tickets, room bookings) is kept in JSON files under data/.
"""

import json
import os
import uuid
from datetime import datetime

from mcp.server.fastmcp import FastMCP

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

EMPLOYEES = [
    {"id": "E1001", "name": "Ananya Rao", "role": "Product Manager", "department": "Product",
     "email": "ananya.rao@nexusdesk.example", "location": "Kolkata",
     "leave_balance": {"casual": 8, "earned": 14, "sick": 6}},
    {"id": "E1002", "name": "Vikram Shah", "role": "Platform Engineer", "department": "Engineering",
     "email": "vikram.shah@nexusdesk.example", "location": "Bengaluru",
     "leave_balance": {"casual": 4, "earned": 11, "sick": 7}},
    {"id": "E1003", "name": "Arjun Mehta", "role": "Data Analyst", "department": "Analytics",
     "email": "arjun.mehta@nexusdesk.example", "location": "Kolkata",
     "leave_balance": {"casual": 9, "earned": 16, "sick": 5}},
    {"id": "E1004", "name": "Priya Nair", "role": "HR Business Partner", "department": "People",
     "email": "priya.nair@nexusdesk.example", "location": "Mumbai",
     "leave_balance": {"casual": 6, "earned": 12, "sick": 8}},
    {"id": "E1005", "name": "Rohan Das", "role": "Support Lead", "department": "IT Support",
     "email": "rohan.das@nexusdesk.example", "location": "Kolkata",
     "leave_balance": {"casual": 2, "earned": 9, "sick": 4}},
]

MEETING_ROOMS = [
    {"room": "Ganges (4 seats)", "features": ["display", "whiteboard"]},
    {"room": "Hooghly (8 seats)", "features": ["display", "video-conf"]},
    {"room": "Sundarbans (12 seats)", "features": ["display", "video-conf", "whiteboard"]},
]


def _load(name, default):
    path = os.path.join(DATA_DIR, name)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return default


def _save(name, obj):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, name), "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


def _find_employee(name):
    matches = [e for e in EMPLOYEES if name.strip().lower() in e["name"].lower()]
    return matches


mcp = FastMCP("NexusDesk Workplace Tools")


@mcp.tool()
def lookup_employee(name: str) -> dict:
    """Look up employees in the company directory by full or partial name."""
    matches = _find_employee(name)
    public = [{k: e[k] for k in ("id", "name", "role", "department", "email", "location")} for e in matches]
    return {"found": bool(matches), "matches": public}


@mcp.tool()
def get_leave_balance(employee_name: str) -> dict:
    """Get remaining leave balances (casual, earned, sick) for an employee by name."""
    matches = _find_employee(employee_name)
    if not matches:
        return {"found": False, "message": f"No employee matching '{employee_name}'."}
    emp = matches[0]
    return {"found": True, "employee": emp["name"], "id": emp["id"], "leave_balance": emp["leave_balance"]}


@mcp.tool()
def create_it_ticket(title: str, description: str, priority: str = "medium") -> dict:
    """Create an IT support ticket. priority is low, medium or high."""
    tickets = _load("tickets.json", [])
    ticket = {
        "id": "INC-" + uuid.uuid4().hex[:6].upper(),
        "title": title,
        "description": description,
        "priority": priority.lower(),
        "status": "open",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    tickets.append(ticket)
    _save("tickets.json", tickets)
    return {"created": True, "ticket": ticket}


@mcp.tool()
def get_ticket_status(ticket_id: str) -> dict:
    """Get the status and details of an existing IT ticket by its ID (e.g. INC-1A2B3C)."""
    tickets = _load("tickets.json", [])
    for t in tickets:
        if t["id"].lower() == ticket_id.strip().lower():
            return {"found": True, "ticket": t}
    return {"found": False, "message": f"No ticket with id {ticket_id}."}


@mcp.tool()
def request_password_reset(employee_name: str) -> dict:
    """Trigger a password-reset link for an employee's workplace account."""
    matches = _find_employee(employee_name)
    if not matches:
        return {"found": False, "message": f"No employee matching '{employee_name}'."}
    emp = matches[0]
    return {
        "reset_triggered": True,
        "employee": emp["name"],
        "sent_to": emp["email"],
        "expires_in_minutes": 30,
        "note": "Simulated action: no real email is sent in this demo.",
    }


@mcp.tool()
def list_meeting_rooms() -> dict:
    """List available meeting rooms with capacity and features."""
    bookings = _load("room_bookings.json", [])
    return {"rooms": MEETING_ROOMS, "existing_bookings": bookings}


@mcp.tool()
def book_meeting_room(room: str, date: str, time: str, booked_by: str) -> dict:
    """Book a meeting room. date is YYYY-MM-DD, time like '15:00'. booked_by is an employee name."""
    room_names = [r["room"] for r in MEETING_ROOMS]
    match = [r for r in MEETING_ROOMS if room.strip().lower() in r["room"].lower()]
    if not match:
        return {"booked": False, "message": f"Unknown room '{room}'. Available: {room_names}"}
    bookings = _load("room_bookings.json", [])
    for b in bookings:
        if b["room"] == match[0]["room"] and b["date"] == date and b["time"] == time:
            return {"booked": False, "message": f"{match[0]['room']} is already booked on {date} at {time}."}
    booking = {"room": match[0]["room"], "date": date, "time": time, "booked_by": booked_by}
    bookings.append(booking)
    _save("room_bookings.json", bookings)
    return {"booked": True, "booking": booking}


if __name__ == "__main__":
    mcp.run()  # stdio transport
