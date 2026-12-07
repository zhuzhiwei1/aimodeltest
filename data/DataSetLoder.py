from modelscope.msdatasets import MsDataset
from loguru import logger
from torch.utils.data.dataloader import DataLoader
from data.AfqmcDataItem import AfqmcDataItem

class DatasetLoader:
    '''
    加载数据集内容, 返回 Dataloader
    '''
    def __init__(self, data_set_name,subset_name=None, data_type='validation'):
        self.data_set = data_set_name
        self.subset_name = subset_name
        self.data_type = data_type     
        self.data_loader, self.data_item_cls = self.get_data_loader()
        
    def get_data_loader(self):
        if self.data_set.startswith('modelscope'):
            data_loader = self.modelscope_data_loader()
            if self.subset_name == 'afqmc':
                data_item_cls = AfqmcDataItem
        else:
            raise ValueError(f'找不到')
        return data_loader, data_item_cls
    
    def modelscope_data_loader(self):
        '''
        从 modelscope 加载数据集 
        '''
        try:
            data = MsDataset.load(self.data_set, subset_name=self.subset_name, split=self.data_type)
        except Exception as e:
            logger.info(f'mdoelscope 加载数据集 {self.data_set / self.subset_name} 出错')
            raise e
        return DataLoader(data, batch_size=1)

    def get_data(self):
        pass
        
if __name__ == "__main__":
    afqmc_data = DatasetLoader('modelscope/clue', 'afqmc',data_type='validation')
    for data in afqmc_data.data:
        print(data)
        break
