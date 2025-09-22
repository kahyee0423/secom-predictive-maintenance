from src import clean
from src import preprocessing
from src import train

def run_full_pipeline():
    print("Starting Data Cleaning...")
    clean.cleaning() 

    print("Starting Data Preprocessing...")
    preprocessing.process_and_save_data()

    print("Starting Model Training...")
    train.train()

    print("Pipeline Complete")

if __name__ == '__main__':
    run_full_pipeline()