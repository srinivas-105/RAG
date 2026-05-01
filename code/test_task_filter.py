"""Test the task-aware filtering implementation"""
from Retriver import extract_task_from_query, matches_task, get_chunk_type

# Test task extraction
print("=== Task Extraction Tests ===")
print("remove employee:", extract_task_from_query("remove employee"))
print("refund issue:", extract_task_from_query("refund issue"))
print("apply tab missing:", extract_task_from_query("apply tab missing"))
print("dispute charge:", extract_task_from_query("dispute charge"))

# Test chunk type detection
print("\n=== Chunk Type Detection Tests ===")
print("Explainable content:", get_chunk_type("You can click on settings to enable this feature."))
print("API metadata:", get_chunk_type('{"applicationId": 123, "type": "test"}'))
print("Config:", get_chunk_type('{"enabled": true, "settings": "default"}'))
print("Heading only:", get_chunk_type("## Getting Started\n## Step 1\n## Step 2"))

# Test task matching
print("\n=== Task Matching Tests ===")
task = extract_task_from_query("remove employee")
print("Task:", task)
print("Matches 'To remove employee from your account':", matches_task("To remove employee from your account", task))
print("Matches 'To add a new employee':", matches_task("To add a new employee", task))
