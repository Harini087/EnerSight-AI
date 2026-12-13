
import os

path = os.path.join("database", "users.json")

with open(path, "rb") as file:
    raw = file.read()

print("FIRST 80 BYTES:")
print(repr(raw[:80]))

print("\nLAST 80 BYTES:")
print(repr(raw[-80:]))

print("\nBYTES AROUND ERROR:")
print(repr(raw[10450:10700]))

print("\nBRACE COUNTS:")
print("Opening { :", raw.count(b"{"))
print("Closing } :", raw.count(b"}"))
print("Opening [ :", raw.count(b"["))
print("Closing ] :", raw.count(b"]"))

print("\nUTF-8 ERROR POSITION:")
try:
    raw.decode("utf-8")
    print("UTF-8 decoding successful")
except UnicodeDecodeError as error:
    print("Error position:", error.start)
    print("Problem bytes:", repr(raw[error.start-10:error.end+10]))
