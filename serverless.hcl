locals {
  region        = get_env("AWS_REGION")
  stage         = get_env("AWS_STAGE")
  account_id    = get_env("AWS_ACCOUNT_ID", "")
  bucket_suffix = local.account_id == "" ? "" : "-${local.account_id}"
  stages = {
    test = {
      name = "Testing"
    }
    staging = {
      name = "Staging"
    },
    prod = {
      name = "Production"
    }
  }
  provider_version = "6.46.0"
  parameter_path   = "/tvo/security-scan"
  service_name     = "tvo-rag-indexer"
  service_bucket   = "${local.service_name}-${local.region}${local.bucket_suffix}"
  log_retention    = 7
  tags_file_path   = "${get_terragrunt_dir()}/common_tags.json"
  common_tags = merge(
    { Project = "Titvo" },
    fileexists(local.tags_file_path) ? jsondecode(file(local.tags_file_path)) : {}
  )
}
