import yaml
import json

def read_yaml(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = yaml.load(f, Loader=yaml.FullLoader) 
    return content

def read_jsonl(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        while current_line := f.readline():
            yield json.loads(current_line)

def write_to_json(obj, file_path):
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(json.dumps(obj))
        
def read_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.loads(f.read())