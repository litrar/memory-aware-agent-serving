# Minimal single-GPU EC2 host for running llama-server.
#
#   terraform init
#   terraform apply -var="key_name=my-key"
#   terraform destroy        # GPU instances bill by the second, tear down when idle
#
# Defaults to g4dn.xlarge (1x NVIDIA T4 16 GB, 4 vCPU, 16 GiB RAM), the
# smallest/cheapest CUDA-capable instance type on AWS.

terraform {
  required_version = ">= 1.5"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

# ---------------------------------------------------------------- variables

variable "region" {
  description = "AWS region allowed by your course account; use the region of your course resources."
  type        = string
  default     = "us-east-2"
}

variable "instance_type" {
  type    = string
  default = "m7i.xlarge"
}

variable "key_name" {
  description = "EC2 key pair name. Existing key unless ssh_public_key_path is supplied."
  type        = string
}

variable "ssh_public_key_path" {
  description = "Optional local PUBLIC key file to register as key_name. Never pass a private key."
  type        = string
  default     = null
}

variable "expected_account_id" {
  description = "Optional AWS account ID that is permitted to receive this deployment."
  type        = string
  default     = null
}

variable "instance_name" {
  type    = string
  default = "cse291-cpu"
}

variable "ssh_cidr" {
  description = "CIDR allowed to SSH in. Narrow this to your own IP (x.x.x.x/32)."
  type        = string

  validation {
    condition     = can(cidrnetmask(var.ssh_cidr)) && var.ssh_cidr != "0.0.0.0/0"
    error_message = "Provide an IPv4 CIDR restricted to your SSH clients, typically your public IP /32."
  }
}

variable "use_spot" {
  description = "Run as a spot instance (~60-70% cheaper, may be interrupted)."
  type        = bool
  default     = false
}

# ---------------------------------------------------------------- provider

provider "aws" {
  region              = var.region
  allowed_account_ids = var.expected_account_id == null ? null : [var.expected_account_id]

  default_tags {
    tags = {
      Project = "cse291-agent-edge-serving"
    }
  }
}

# ---------------------------------------------------------------- lookups

# Default VPC/subnets avoid creating any networking resources.
data "aws_vpc" "default" {
  default = true
}

# Ubuntu 22.04 with NVIDIA driver + CUDA preinstalled, so no driver setup is needed.
data "aws_ami" "gpu" {
  most_recent = true
  owners      = ["099720109477"]

  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd*/ubuntu-jammy-22.04-amd64-server-*"]
  }

  filter {
    name   = "architecture"
    values = ["x86_64"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

# ---------------------------------------------------------------- resources

resource "aws_key_pair" "ssh" {
  count = var.ssh_public_key_path == null ? 0 : 1

  key_name   = var.key_name
  public_key = file(pathexpand(var.ssh_public_key_path))
}

resource "aws_security_group" "gpu" {
  name_prefix = "cse291-gpu-"
  description = "SSH only; reach llama-server via an SSH tunnel"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "SSH"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.ssh_cidr]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "gpu" {
  ami                    = data.aws_ami.gpu.id
  instance_type          = var.instance_type
  key_name               = var.ssh_public_key_path == null ? var.key_name : aws_key_pair.ssh[0].key_name
  vpc_security_group_ids = [aws_security_group.gpu.id]

  dynamic "instance_market_options" {
    for_each = var.use_spot ? [1] : []
    content {
      market_type = "spot"
      spot_options {
        spot_instance_type             = "one-time"
        instance_interruption_behavior = "terminate"
      }
    }
  }

  # Size is left unset so the volume matches the AMI snapshot (the minimum allowed).
  root_block_device {
    volume_type           = "gp3"
    volume_size           = 40
    delete_on_termination = true
  }

  metadata_options {
    http_tokens = "required"
  }

  tags = {
    Name = var.instance_name
  }
}

# ---------------------------------------------------------------- outputs

output "public_ip" {
  value = aws_instance.gpu.public_ip
}

output "instance_id" {
  value = aws_instance.gpu.id
}

output "ssh" {
  value = "ssh -i <path-to-${var.key_name}.pem> -L 8080:localhost:8080 ubuntu@${aws_instance.gpu.public_dns}"
}

output "ami" {
  value = data.aws_ami.gpu.name
}
