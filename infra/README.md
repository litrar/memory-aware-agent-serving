# Course EC2 deployment from macOS

Terraform runs on the Mac; inference and Linux memory monitoring run on EC2.
This configuration creates a new instance, security group and, optionally, SSH
public key registration. It does not adopt or manage the team's existing instance.

## Prepare credentials and a key

Use the course portal's **Generate API Keys (for CLI/scripting)** link, rather
than the credentials of a separately registered personal AWS account. Configure
a named AWS profile `cse291` locally. Temporary credentials require the session
token as well as the access key and secret key. Do not paste credentials into
chat, Terraform variables, or source code.

The current local setup uses ignored `.local/aws/config` and
`.local/aws/credentials` files instead of changing the default AWS profile:

```bash
# Run from the repository root. Save the course credentials locally beforehand.
export AWS_CONFIG_FILE="$PWD/.local/aws/config"
export AWS_SHARED_CREDENTIALS_FILE="$PWD/.local/aws/credentials"
export AWS_PROFILE=cse291
aws sts get-caller-identity
```

The credentials file is an INI file with a `[cse291]` section containing
`aws_access_key_id`, `aws_secret_access_key`, and, when provided,
`aws_session_token`. Its values belong only in the ignored local file. Restrict
its permissions with `chmod 600 .local/aws/credentials`.

Generate an independent SSH private key locally and register only its public key:

```bash
mkdir -p .local/ssh
chmod 700 .local/ssh
# Use a new filename; do not overwrite an existing key.
ssh-keygen -t ed25519 -f .local/ssh/YOUR_KEY_NAME -C cse291
```

The prepared local environment already contains its own key; reuse it rather
than regenerating it. Terraform receives only the `.pub` path. If
`ssh_public_key_path` is omitted, `key_name` must identify an existing EC2 key pair.

## Review and create

Copy `infra/course.tfvars.example` to `infra/course.tfvars`, then set the course
account ID, region, unique names, public key path and your public IPv4 `/32`.
The region must be allowed by the course account. Existing course resources
were observed in `us-west-2`; the original module default remains `us-east-2`.

The local Terraform binary is `.local/bin/terraform`. With credentials configured:

```bash
.local/bin/terraform -chdir=infra init
.local/bin/terraform -chdir=infra validate
.local/bin/terraform -chdir=infra plan -var-file=course.tfvars -out=course.tfplan
# Inspect the plan before creating resources; this starts billable resources.
.local/bin/terraform -chdir=infra apply course.tfplan
.local/bin/terraform -chdir=infra output
```

Verify that the plan targets the course account and creates only your new
resources. `expected_account_id` rejects credentials from a different account.
The default AMI is Ubuntu 22.04 with GPU tools; inspect the selected AMI and root
volume size in the plan. Terraform does not install the repository, model or
Python dependencies. The Phase 1 orchestrator still uses CPU inference (`-ngl 0`).

## Connect and stop

Use the `public_ip` output and your matching private key:

```bash
ssh -i .local/ssh/YOUR_KEY_NAME -L 8080:localhost:8080 ubuntu@PUBLIC_IP
```

After boot, inspect the environment before following the repository's Setup and
Quick start instructions. Keep experiments alone on the host. Save workload
snapshots, configuration, events, memory samples and server logs together.

For a temporary pause, stop only your new instance, using its `instance_id` output:

```bash
aws ec2 stop-instances --region us-west-2 --instance-ids YOUR_NEW_INSTANCE_ID
```

EBS storage continues to incur charges while stopped. Restarting may change the
public IP. When permanently finished, copy the results off the instance before
running `terraform -chdir=infra destroy -var-file=course.tfvars` (use the same
Terraform executable as above). Destroy deletes the instance and its root volume.
Keep Terraform state locally: it is needed to manage and remove these resources.
