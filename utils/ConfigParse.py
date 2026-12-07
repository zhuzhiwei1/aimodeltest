from configparser import ConfigParser


def config_parse(config_file):
    config = ConfigParser()
    config.read(config_file)
    return config

configs = config_parse('config.ini')

if __name__ == '__main__':
    print(configs.get('Settings', 'zhipuai_api_key'))
