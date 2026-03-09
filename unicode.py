import unicodedata

# --------- USER CONFIGURATION -----------
INPUT_FILE = 'ref.txt'
OUTPUT_FILE = 'ref_new.txt'
LOG_REMOVED = True
# ----------------------------------------

# List of explicit suspicious Unicode code points (AI watermarks + others)
SUSPICIOUS_CHARS = set([
    '\u00AD',  # Soft Hyphen
    '\u034F',  # Combining Grapheme Joiner
    '\u180E',  # Mongolian Vowel Separator
    '\u200B',  # Zero Width Space
    '\u200C',  # Zero Width Non-Joiner
    '\u200D',  # Zero Width Joiner
    '\u200E',  # Left-to-Right Mark
    '\u200F',  # Right-to-Left Mark
    '\u202A',  # Left-to-Right Embedding
    '\u202B',  # Right-to-Left Embedding
    '\u202C',  # Pop Directional Formatting
    '\u202D',  # Left-to-Right Override
    '\u202E',  # Right-to-Left Override
    '\u2060',  # Word Joiner
    '\u2066',  # Left-to-Right Isolate
    '\u2067',  # Right-to-Left Isolate
    '\u2068',  # First Strong Isolate
    '\u2069',  # Pop Directional Isolate
    '\uFEFF',  # Zero Width No-Break Space
])

def is_suspicious(c):
    code = ord(c)
    cat = unicodedata.category(c)
    # 1. Remove if in explicit suspicious character set
    if c in SUSPICIOUS_CHARS:
        return True
    # 2. Remove all Unicode "format" characters
    if cat == 'Cf':
        return True
    # 3. Remove ASCII control chars except tab, LF, CR
    if 0 <= code < 32 and code not in (9, 10, 13):
        return True
    # 4. Remove ASCII DEL (127)
    if code == 127:
        return True
    return False

def clean_text(text, log_removed=False):
    removed = []
    cleaned = []
    for c in text:
        if is_suspicious(c):
            removed.append((c, ord(c), unicodedata.name(c, 'UNKNOWN')))
        else:
            cleaned.append(c)
    if log_removed and removed:
        print("Removed characters (char, codepoint, name):")
        for char, code, name in removed:
            print(f"{repr(char)}\tU+{code:04X}\t{name}")
    return ''.join(cleaned), len(removed)

def main():
    with open(INPUT_FILE, 'r', encoding='utf-8') as infile:
        text = infile.read()
    cleaned, num_removed = clean_text(text, log_removed=LOG_REMOVED)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as outfile:
        outfile.write(cleaned)
    print(f"Cleaned file written to: {OUTPUT_FILE}")
    print(f"Total number of removed suspicious characters: {num_removed}")

    # Optional: audit for leftovers
    leftovers = [(i, c, ord(c), unicodedata.name(c, 'UNKNOWN'))
                 for i, c in enumerate(cleaned) if is_suspicious(c)]
    if leftovers:
        print("WARNING: Still found suspicious characters after cleaning:")
        for i, c, code, name in leftovers:
            print(f"Index {i}: {repr(c)} U+{code:04X} {name}")
    else:
        print("No suspicious characters remain in cleaned file.")

if __name__ == "__main__":
    main()
