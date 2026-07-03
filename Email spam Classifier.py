Python 

from pyspark.sql import SparkSession
from pyspark.ml.feature import Tokenizer, HashingTF, IDF, StringIndexer
from pyspark.ml.classification import LogisticRegression
from pyspark.ml import Pipeline

# Create Spark Session
spark = SparkSession.builder.appName("EmailSpamClassifier").getOrCreate()

# Sample Data
data = [
    ("Congratulations! You won a lottery", "spam"),
    ("Claim your free prize now", "spam"),
    ("Meeting at 10 AM tomorrow", "ham"),
    ("Project report submission", "ham"),
    ("Win cash rewards instantly", "spam"),
    ("Team meeting has been postponed", "ham")
]

# Create DataFrame
df = spark.createDataFrame(data, ["text", "label"])

# Convert label to numeric
label_indexer = StringIndexer(inputCol="label", outputCol="labelIndex")

# Text Processing
tokenizer = Tokenizer(inputCol="text", outputCol="words")
hashingTF = HashingTF(inputCol="words", outputCol="rawFeatures", numFeatures=1000)
idf = IDF(inputCol="rawFeatures", outputCol="features")

# Machine Learning Model
lr = LogisticRegression(featuresCol="features", labelCol="labelIndex")

# Pipeline
pipeline = Pipeline(stages=[
    label_indexer,
    tokenizer,
    hashingTF,
    idf,
    lr
])

# Train Model
model = pipeline.fit(df)

# Prediction
predictions = model.transform(df)

# Display Results
predictions.select("text", "label", "prediction").show()

# Stop Spark Session
spark.stop()


Code Explanation (Short)
SparkSession – PySpark application start pannum.
DataFrame – Email data store pannum.
Tokenizer – Email text-ah words-a split pannum.
HashingTF – Words-ah numerical features-a convert pannum.
IDF – Important words-ku weight kudukkum.
StringIndexer – Spam/Ham labels-ah numbers-a convert pannum.
LogisticRegression – Spam illa normal email-nu classify pannum.
Pipeline – Ella steps-ai onna execute pannum.
transform() – Prediction generate pannum