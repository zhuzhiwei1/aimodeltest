import yaml

class YamlReader:
    def __init__(self, file_path='./AiTestModel/config.yaml'):
        self.file_path = file_path
        self.data = None

    def read_yaml(self):
        with open(self.file_path, 'r', encoding='utf-8') as file:
            self.data = yaml.safe_load(file)
        return self.data

    def get_model_path(self):
        return self.data.get('model_path', '')

    def get_model_file(self):
        return self.data.get('model_file', '')

    def get_model_type(self):
        return self.data.get('model_type', '')

    def get_model_name(self):
        return self.data.get('model_name', '')

    def get_device(self):
        return self.data.get('device', '')

    def get_run_num(self):
        return self.data.get('run_num', '')
    
    def get_big_test_model(self):
        return self.data.get('big_test_model', '')
    
    def get_test_data(self):
        return self.data.get('test_data', '')
    
    def get_big_model_test_key(self):
        return self.data.get('big_model_test_key', '')
    
    def get_big_model_test_num(self):
        return self.data.get('big_model_test_num', '')
    
    def get_big_expect_model(self):
        return self.data.get('big_expect_model', '')
    
    def get_big_model_test_threads(self):
        return self.data.get('big_model_test_threads', '')