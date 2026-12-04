# Personal AWS Terraform exercise

This directory has its own Terraform state, separate from `infra/`. It creates
one `t3.micro` Amazon Linux 2023 instance, an 8 GiB gp3 root disk, an SSH security
group and a public key registration in your personal AWS account. It is for
learning Terraform, not for running the Qwen Phase 1 inference workload.
Free Tier eligibility does not mean unlimited free use: verify your account's
plan, credits and resource eligibility before applying.

## Authenticate locally

The installed AWS CLI supports browser login:

```bash
aws login --profile terraform-personal-login
```

Select your personal account and the `us-east-2` region. Then configure a separate
profile named `terraform-personal` with:

```ini
[profile terraform-personal]
region = us-east-2
credential_process = aws configure export-credentials --profile terraform-personal-login --format process
```

This bridge lets the pinned Terraform AWS provider use the CLI-managed temporary
credentials. Do not run `export-credentials` by itself or paste its secret output
into chat. Verify the account with `aws sts get-caller-identity --profile
terraform-personal`. The login profile must remain separate to avoid recursion.

## Learn the lifecycle

Create a local `personal.tfvars` file with `expected_account_id` (your personal
account), `ssh_cidr` (your public IPv4 `/32`), and `ssh_public_key_path` (the path
to a local `.pub` key; relative paths resolve from this directory).

From the repository root:

```bash
.local/bin/terraform -chdir=infra/sandbox init
.local/bin/terraform -chdir=infra/sandbox validate
.local/bin/terraform -chdir=infra/sandbox plan -var-file=personal.tfvars -out=personal.tfplan
# Review the planned resources and account before creating anything.
.local/bin/terraform -chdir=infra/sandbox apply personal.tfplan
.local/bin/terraform -chdir=infra/sandbox output
```

Connect as `ec2-user` with the matching private key and the output public IP.
When finished, use `terraform -chdir=infra/sandbox destroy
-var-file=personal.tfvars` with the same Terraform executable to remove only
this exercise's resources. Retain its state until cleanup is complete.
