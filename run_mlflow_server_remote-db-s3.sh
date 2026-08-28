# remove comments and empty lines
export $(grep -v '^#' .env_mlflow | grep -v '^$' | xargs)

DB_URL=postgresql://$DB_DESTINATION_USER:$DB_DESTINATION_PASSWORD@$DB_DESTINATION_HOST:$DB_DESTINATION_PORT/$DB_DESTINATION_NAME?sslmode=require

# listen from all connections (from Airflow Docker) - set to 0.0.0.0

mlflow server \
  --host 0.0.0.0 --port 5000 \
  --backend-store-uri $DB_URL \
  --registry-store-uri $DB_URL \
  --default-artifact-root s3://$S3_BUCKET_NAME