"""Quick utility to delete HITL test threads from pitchprobe_checkpoints.db"""
import sqlite3

conn = sqlite3.connect("pitchprobe_checkpoints.db")

thread_prefixes = ["restart-stripe-hitl", "approve-airbnb-hitl", "custom-airbnb-hitl"]

for prefix in thread_prefixes:
    for table in ["checkpoints", "writes", "checkpoint_blobs"]:
        try:
            cur = conn.execute(f"DELETE FROM {table} WHERE thread_id LIKE ?", (f"{prefix}%",))
            print(f"  {table}: deleted {cur.rowcount} rows with prefix '{prefix}'")
        except sqlite3.OperationalError as e:
            # Table may not exist in older schemas
            print(f"  {table}: skipped ({e})")

conn.commit()
conn.close()
print("\n✅ Cleanup complete.")