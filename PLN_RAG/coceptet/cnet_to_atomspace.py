import gzip
import csv
import json
import hashlib
import sys
import os

INPUT_FILE = 'conceptnet-assertions-5.7.0.csv.gz'
OUTPUT_FILE = 'conceptnet_pln_light.metta'

# Mapping ConceptNet relations to PLN Light Predicates
RELATION_MAP = {
    '/r/IsA': 'type',              
    '/r/HasProperty': 'attribute', 
    '/r/UsedFor': 'used_for',      
    '/r/PartOf': 'part_of'         
}

MIN_WEIGHT = 2.0
LANGUAGE_FILTER = '/c/en/'

def clean_concept(uri):
    """
    Cleans URI and converts spaces to underscores for valid Atom syntax.
    Example: /c/en/ice_cream -> ice_cream
    """
    if not uri.startswith(LANGUAGE_FILTER):
        return None
    clean = uri.replace(LANGUAGE_FILTER, '')
    clean = clean.split('/')[0]
    # Replace spaces with underscores to make them valid Symbols/Atoms
    return clean.replace(' ', '_').replace('-', '_')

def calculate_stv(weight):
    strength = 1.0
    confidence = weight / (weight + 0.2)
    if confidence >= 1.0: confidence = 0.9999
    return f"(STV {strength} {confidence:.4f})"

def generate_unique_id(prefix, *args):
    content = "".join(str(a) for a in args)
    hash_object = hashlib.md5(content.encode())
    return f"{prefix}_{hash_object.hexdigest()[:10]}"

def generate_line(relation_type, source, target, weight):
    stv = calculate_stv(weight)
    
    # Use the simple predicate map
    predicate = RELATION_MAP.get(relation_type)
    if not predicate: return None

    # Structure: (predicate subject object)
    atom_structure = f'({predicate} {source} {target})'
    
    # ID Generation
    stmt_id = generate_unique_id("kb_cnet", relation_type, source, target)

    # Format: (: ID ATOM STV)
    return f"(: {stmt_id} {atom_structure} {stv})"

def process_conceptnet():
    print(f"Processing {INPUT_FILE} -> {OUTPUT_FILE} (PLN Light Mode)...")
    
    count = 0
    exported_count = 0
    
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return

    with gzip.open(INPUT_FILE, 'rt', encoding='utf-8') as f, \
         open(OUTPUT_FILE, 'w', encoding='utf-8') as out:
        
        reader = csv.reader(f, delimiter='\t')
        
        for row in reader:
            count += 1
            if count % 100000 == 0:
                print(f"Scanned {count} lines... Exported {exported_count} atoms.", end='\r')

            if len(row) < 5: continue
            uri, relation, start, end, metadata_json = row

            if relation not in RELATION_MAP: continue

            subj = clean_concept(start)
            obj = clean_concept(end)
            
            if not subj or not obj: continue
                
            try:
                meta = json.loads(metadata_json)
                weight = float(meta.get('weight', 1.0))
                if weight < MIN_WEIGHT: continue
            except:
                continue

            line = generate_line(relation, subj, obj, weight)
            
            if line:
                out.write(line + "\n")
                exported_count += 1

    print(f"\nDone! Exported {exported_count} simplified atoms.")

if __name__ == "__main__":
    process_conceptnet()