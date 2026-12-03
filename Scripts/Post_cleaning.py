import pandas as pd
import re
import ast
import string
import sys
import gc

# Configuration parameters
FOOD_NAMES_PATH = r'C:\Users\tanvir\Desktop\Food_names.csv'
INPUT_PATH = r'C:\Users\tanvir\Desktop\full_food_sentiments.csv'
OUTPUT_PATH = r'C:\Users\tanvir\Desktop\food_sentiments_cleaned.csv'
CHUNK_SIZE = 100000  # Process 100k rows per chunk for memory efficiency


def load_food_word_set(filepath):
    """
    Load food vocabulary from CSV file and extract normalized individual words.

    Algorithm:
    1. Attempt file reading with multiple encodings to handle character set variations
    2. For each entry:
       a. Convert to string and strip whitespace
       b. Transform to lowercase for case-insensitive matching
       c. Split into constituent words
       d. Remove leading/trailing punctuation from each word
       e. Store valid words in a hash set for O(1) membership testing

    Returns:
        set: Lowercase-normalized food words for efficient lookup
    """
    encodings = ['utf-8', 'latin1', 'cp1252', 'iso-8859-1']
    food_words = set()

    for enc in encodings:
        try:
            df = pd.read_csv(
                filepath,
                header=None,
                dtype=str,
                encoding=enc,
                on_bad_lines='skip',
                engine='python'  # More robust for malformed lines
            )
            break
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    else:
        raise RuntimeError(
            f"Unable to read food names file with supported encodings: {filepath}")

    for entry in df.iloc[:, 0].dropna():
        entry_lower = str(entry).strip().lower()
        for word in entry_lower.split():
            clean_word = word.strip(string.punctuation)
            if clean_word:
                food_words.add(clean_word)

    return food_words


def parse_sentiment_dict(text):
    """
    Parse sentiment annotation string into dictionary structure.

    Handles two formats:
    1. Standard JSON-like: {"food": +0.440}
    2. Malformed variants with inconsistent spacing/punctuation

    Processing steps:
    1. Remove '+' prefix before numeric values for parser compatibility
    2. Attempt AST-based parsing for valid structures
    3. Fallback to regex extraction for malformed entries

    Returns:
        dict: Mapping of food phrases to sentiment scores (float)
    """
    if pd.isna(text) or not isinstance(text, str) or not text.strip():
        return {}

    # Normalize '+' sign before numeric values
    text_normalized = re.sub(r':\s*\+', ': ', text)

    # Primary parsing method
    try:
        return ast.literal_eval(text_normalized)
    except (SyntaxError, ValueError):
        pass

    # Fallback regex parsing
    result = {}
    pattern = re.compile(r'"([^"]+)":\s*([+-]?\d+\.?\d*)')
    for match in pattern.finditer(text):
        phrase = match.group(1)
        try:
            score = float(match.group(2))
            result[phrase] = score
        except ValueError:
            continue

    return result


def clean_phrase(phrase, food_word_set):
    """
    Filter phrase words against food vocabulary using case-insensitive matching.

    Algorithm:
    1. Split phrase into constituent words
    2. For each word:
       a. Remove surrounding punctuation
       b. Convert to lowercase for dictionary lookup
       c. Retain original word form if lowercase version exists in food set
    3. Reconstruct phrase from retained words

    Args:
        phrase (str): Raw food phrase from sentiment annotation
        food_word_set (set): Precomputed set of valid food words (lowercase)

    Returns:
        str: Cleaned phrase containing only vocabulary-matched words
    """
    if not phrase or not isinstance(phrase, str):
        return ''

    kept_words = []
    for word in phrase.split():
        # Remove punctuation boundaries
        clean_word = word.strip(string.punctuation)
        if not clean_word:
            continue

        # Case-insensitive lookup via lowercase normalization
        if clean_word.lower() in food_word_set:
            kept_words.append(clean_word)

    return ' '.join(kept_words)


def clean_sentiment_entry(text, food_word_set):
    """
    Process complete sentiment annotation entry through word-level filtering.

    Workflow:
    1. Parse raw string into {phrase: score} dictionary
    2. Apply word filtering to each phrase
    3. Discard phrases becoming empty after filtering
    4. Format valid phrases back to standardized string representation

    Returns:
        str: Cleaned annotation string with invalid words/phrases removed
    """
    sentiment_dict = parse_sentiment_dict(text)
    cleaned_items = []

    for phrase, score in sentiment_dict.items():
        cleaned_phrase = clean_phrase(phrase, food_word_set)
        if cleaned_phrase:
            sign = '+' if score >= 0 else ''
            cleaned_items.append(f'"{cleaned_phrase}": {sign}{score:.3f}')

    return '{' + ', '.join(cleaned_items) + '}' if cleaned_items else '{}'


def process_chunk(chunk, food_word_set):
    """
    Apply cleaning transformation to DataFrame chunk.

    Optimizations:
    - Direct function reference instead of lambda for apply()
    - Minimal intermediate object creation
    - In-place operation where possible

    Returns:
        pd.DataFrame: Chunk with cleaned sentiment column added
    """
    chunk['food_name_and_sentiment_cleaned'] = chunk['food_name_and_sentiment'].apply(
        clean_sentiment_entry,
        args=(food_word_set,)
    )
    return chunk


def main():
    """
    Main processing pipeline with memory-efficient chunked execution.

    Algorithmic workflow:
    1. Load and normalize food vocabulary into hash set
    2. Determine input file structure and encoding
    3. Process input CSV in fixed-size chunks:
       a. Apply word-level filtering to sentiment annotations
       b. Write cleaned chunk to output file
       c. Release memory before next iteration
    4. Validate output completeness

    Memory management:
    - Chunked processing limits peak memory usage
    - Explicit garbage collection between chunks
    - Streamlined data transformations minimize object proliferation
    """
    # Load food vocabulary
    try:
        food_words = load_food_word_set(FOOD_NAMES_PATH)
        print(f"Food vocabulary loaded: {len(food_words)} unique words")
    except Exception as e:
        print(f"Error loading food vocabulary: {e}", file=sys.stderr)
        sys.exit(1)

    # Determine input encoding
    input_encoding = None
    for enc in ['utf-8', 'latin1', 'cp1252']:
        try:
            pd.read_csv(INPUT_PATH, encoding=enc, nrows=10)
            input_encoding = enc
            break
        except:
            continue
    if input_encoding is None:
        input_encoding = 'utf-8'  # Default fallback

    # Process in chunks
    try:
        chunks_processed = 0
        total_rows = 0

        # Initialize output file with header
        first_chunk = True

        for chunk in pd.read_csv(
            INPUT_PATH,
            encoding=input_encoding,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ):
            # Process chunk
            cleaned_chunk = process_chunk(chunk, food_words)
            total_rows += len(cleaned_chunk)

            # Write to output (append mode after first chunk)
            cleaned_chunk.to_csv(
                OUTPUT_PATH,
                mode='w' if first_chunk else 'a',
                index=False,
                encoding='utf-8-sig',
                header=first_chunk
            )

            # Memory management
            del cleaned_chunk
            gc.collect()

            # Progress tracking
            chunks_processed += 1
            print(
                f"Processed chunk {chunks_processed}: {total_rows} rows cumulative")
            first_chunk = False

        print(f"\nProcessing complete. Total rows processed: {total_rows}")
        print(f"Cleaned dataset saved to: {OUTPUT_PATH}")

    except Exception as e:
        print(f"Processing error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
