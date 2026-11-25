from src.nlp.deduplicator import Deduplicator

dedup = Deduplicator(stability_threshold=3, release_threshold=2)

# Test 1: Repeated frames
for _ in range(10):
    dedup.update("ب")

print("Test 1:", dedup.get_text())

# Test 2: Release hand and repeat the letter
dedup.update(None)
dedup.update(None)

for _ in range(3):
    dedup.update("ب")

print("Test 2:", dedup.get_text())

# Test 3: Add space
dedup.add_space()

for _ in range(3):
    dedup.update("ا")

print("Test 3:", dedup.get_text())