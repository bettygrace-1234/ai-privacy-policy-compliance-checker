
import sqlite3

DATABASE_NAME = "compliance_results.db"


def create_database():
    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    # Store information about each privacy policy
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS policies (
            policy_id INTEGER PRIMARY KEY AUTOINCREMENT,
            policy_name TEXT NOT NULL,
            source_file TEXT,
            analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Store individual compliance analysis findings
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS findings (
            finding_id INTEGER PRIMARY KEY AUTOINCREMENT,
            policy_id INTEGER NOT NULL,
            requirement TEXT NOT NULL,
            rule_evidence TEXT,
            llm_analysis TEXT,
            evidence_status TEXT,
            FOREIGN KEY (policy_id) REFERENCES policies(policy_id)
        )
    """)

    connection.commit()
    connection.close()

    print("Database and tables created successfully!")


def save_policy(policy_name, source_file):
    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    cursor.execute(
        "INSERT INTO policies (policy_name, source_file) VALUES (?, ?)",
        (policy_name, source_file)
    )

    policy_id = cursor.lastrowid
    connection.commit()
    connection.close()

    return policy_id


def save_finding(
    policy_id,
    requirement,
    rule_evidence,
    llm_analysis="",
    evidence_status="EVIDENCE FOUND"
):
    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO findings
        (policy_id, requirement, rule_evidence, llm_analysis, evidence_status)
        VALUES (?, ?, ?, ?, ?)
    """, (
        policy_id,
        requirement,
        rule_evidence,
        llm_analysis,
        evidence_status
    ))

    connection.commit()
    connection.close()


def view_policies():
    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    cursor.execute("SELECT * FROM policies")
    rows = cursor.fetchall()

    for row in rows:
        print(row)

    connection.close()


def view_findings():
    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT requirement, evidence_status
        FROM findings
        ORDER BY finding_id DESC
    """)

    rows = cursor.fetchall()

    print("\nSAVED COMPLIANCE FINDINGS")
    print("-------------------------")

    for row in rows:
        print(f"{row[0]}: {row[1]}")

    print("\nTotal findings saved:", len(rows))

    connection.close()


if __name__ == "__main__":
    view_policies()
    view_findings()